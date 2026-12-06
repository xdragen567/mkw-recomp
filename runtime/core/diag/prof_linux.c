// MKW_PROFILE=<start s>,<seconds>[,<file>]  (Linux): a sampling profiler of every thread, for finding what the replay
// and game threads spend a frame on and what they wait for. Fills in perf.c's weak prof_sampler_* (prof_win.c does it on
// Windows). Test aid: nothing runs unless the variable is set. MKW_PROFILE=1 means "10,30".
// A thread of its own sends a real-time signal to each thread of the process in turn (about 200 samples a second per
// thread); the handler stores the interrupted PC and a short call chain (backtrace(); it stops where unwind tables
// end, e.g. in lifted game code). When the window is over, the report goes to the log ("prof:" lines) and to a file:
// per thread (the replay, render and main threads are named), its busy share, the functions it was busy in, and what
// it waited in, with the first caller outside libc / the Vulkan loader.
#if defined(__linux__) && !defined(__ANDROID__)
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <execinfo.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include "cfg.h"
#include "host.h"
#include "prof.h"

#define LP_SIG (SIGRTMIN + 2)
#define LP_DEPTH 14
#define LP_MAX (1 << 20)
typedef struct { int tid, n; void *pc[LP_DEPTH]; } Sample;
static Sample *S;
static volatile long S_n;
static volatile int S_ack;
static int started, done;
static char spec[300];

static void on_sig(int sig, siginfo_t *si, void *ucv) {
    (void)sig, (void)si;
    long i = __atomic_fetch_add(&S_n, 1, __ATOMIC_RELAXED);
    if (i < LP_MAX) {
        void *tmp[LP_DEPTH + 3];
        int k = backtrace(tmp, LP_DEPTH + 3), j = 0;
        Sample *s = &S[i];
        s->tid = (int)syscall(SYS_gettid);
#ifdef __aarch64__
        s->pc[j++] = (void *)((ucontext_t *)ucv)->uc_mcontext.pc;
#else
        s->pc[j++] = (void *)((ucontext_t *)ucv)->uc_mcontext.gregs[REG_RIP];
#endif
        for (int m = 2; m < k && j < LP_DEPTH; m++) s->pc[j++] = (char *)tmp[m] - 1;   // a return address: inside the call, not after it
        s->n = j;
    }
    __atomic_store_n(&S_ack, 1, __ATOMIC_RELEASE);
}

// ---- symbols: dladdr (dynamic symbols), then the file's own .symtab for what dladdr does not know (static functions)
typedef struct { char *path; unsigned char *map; size_t len; Elf64_Sym *sym; size_t nsym; const char *str; } Img;
static Img img[64];
static int nimg;

static Img *img_for(const char *path) {
    for (int i = 0; i < nimg; i++) if (!strcmp(img[i].path, path)) return &img[i];
    if (nimg >= 64) return NULL;
    Img *m = &img[nimg++];
    memset(m, 0, sizeof *m);
    m->path = strdup(path);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); return m; }
    m->len = (size_t)st.st_size;
    m->map = mmap(NULL, m->len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; return m; }
    Elf64_Ehdr *eh = (Elf64_Ehdr *)m->map;
    if (m->len < sizeof *eh || memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_shoff + (size_t)eh->e_shnum * sizeof(Elf64_Shdr) > m->len) return m;
    Elf64_Shdr *sh = (Elf64_Shdr *)(m->map + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; i++)
        if (sh[i].sh_type == SHT_SYMTAB && sh[i].sh_link < eh->e_shnum && sh[i].sh_offset + sh[i].sh_size <= m->len) {
            m->sym = (Elf64_Sym *)(m->map + sh[i].sh_offset);
            m->nsym = sh[i].sh_size / sizeof(Elf64_Sym);
            m->str = (const char *)(m->map + sh[sh[i].sh_link].sh_offset);
        }
    return m;
}

static const char *base_name(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }

#define CACHE 65536
static struct { void *pc; char f[110], m[40]; } cache[CACHE];
static void sym_raw(void *pc, char *out, size_t n, char *mod, size_t mn);
static void sym_of(void *pc, char *out, size_t n, char *mod, size_t mn) {   // memoized: a sample is looked up many times
    unsigned h = (unsigned)(((uintptr_t)pc >> 2) * 2654435761u) % CACHE;
    if (cache[h].pc != pc) { cache[h].pc = pc; sym_raw(pc, cache[h].f, sizeof cache[h].f, cache[h].m, sizeof cache[h].m); }
    snprintf(out, n, "%s", cache[h].f); snprintf(mod, mn, "%s", cache[h].m);
}
static void sym_raw(void *pc, char *out, size_t n, char *mod, size_t mn) {
    Dl_info d;
    // a return address points after the call: look one byte back (the interrupted PC is exact, close enough)
    if (!dladdr(pc, &d) || !d.dli_fname) { snprintf(out, n, "?%p", pc); snprintf(mod, mn, "?"); return; }
    snprintf(mod, mn, "%s", base_name(d.dli_fname));
    uintptr_t off = (uintptr_t)pc - (uintptr_t)d.dli_fbase;
    Img *m = img_for(d.dli_fname);
    const char *best = NULL;
    uintptr_t bv = 0;
    if (m && m->sym)
        for (size_t i = 0; i < m->nsym; i++) {
            Elf64_Sym *y = &m->sym[i];
            if (ELF64_ST_TYPE(y->st_info) != STT_FUNC || !y->st_value || y->st_value > off) continue;
            if (off - y->st_value < (y->st_size ? y->st_size : 1) + 1 && y->st_value >= bv) bv = y->st_value, best = m->str + y->st_name;
        }
    if (best) snprintf(out, n, "%s", best);   // the file's own table first: dladdr names the nearest *exported* symbol, which is often another function
    else if (d.dli_sname && (uintptr_t)pc - (uintptr_t)d.dli_saddr < 0x4000) snprintf(out, n, "%s", d.dli_sname);
    else snprintf(out, n, "%s+0x%lx", mod, (unsigned long)off);
}

// ---- aggregation
#define NK 4096
typedef struct { char key[110]; long n; } Ent;
typedef struct { Ent *e; int n; } Tab;
static void bump(Tab *t, const char *k) {
    for (int i = 0; i < t->n; i++) if (!strcmp(t->e[i].key, k)) { t->e[i].n++; return; }
    if (t->n < NK) { snprintf(t->e[t->n].key, sizeof t->e[0].key, "%s", k); t->e[t->n++].n = 1; }
}
static int cmp_ent(const void *a, const void *b) { return (int)(((const Ent *)b)->n - ((const Ent *)a)->n); }

static int is_wait(const char *f) {
    static const char *w[] = {"futex", "pthread_cond", "pthread_mutex", "__lll", "sem_", "poll", "nanosleep", "usleep", "vkWait", "vkQueue", "vkAcquire",
                              "__GI___", "syscall", "ioctl", "__read", "__libc_read", "pthread_join", "clock_nanosleep", "epoll", "select", "recv", "accept", "wait"};
    for (unsigned i = 0; i < sizeof w / sizeof *w; i++) if (strstr(f, w[i])) return 1;
    return 0;
}
static int is_plumbing(const char *mod, const char *f) {
    return !strncmp(mod, "libc", 4) || !strncmp(mod, "libpthread", 10) || !strncmp(mod, "ld-linux", 8) || !strncmp(mod, "libvulkan", 9) ||
           !strncmp(f, "plat_", 5);
}

static void report(const char *outfile, double secs, unsigned long rounds) {
    long n = S_n < LP_MAX ? S_n : LP_MAX;
    FILE *fo = fopen(outfile, "w");
    int tids[512], nt = 0;
    for (long i = 0; i < n; i++) {
        int k = 0;
        while (k < nt && tids[k] != S[i].tid) k++;
        if (k == nt && nt < 512) tids[nt++] = S[i].tid;
    }
    Ent *buf = calloc(NK * 4, sizeof(Ent));
    char head[200];
    snprintf(head, sizeof head, "prof: %ld samples of %d threads in %.0f s (%lu rounds); render tid %u, replay tid %u, main tid %u",
             n, nt, secs, rounds, prof_render_tid, prof_replay_tid, prof_main_tid);
    rt_log("%s", head);
    if (fo) fprintf(fo, "%s\n", head);
#define OUT(...) do { char _b[400]; snprintf(_b, sizeof _b, __VA_ARGS__); rt_log("%s", _b); if (fo) fprintf(fo, "%s\n", _b); } while (0)
    for (int t = 0; t < nt; t++) {
        long tot = 0, busy = 0;
        Tab leaf = {buf, 0}, incl = {buf + NK, 0}, wcall = {buf + 2 * NK, 0}, wleaf = {buf + 3 * NK, 0};
        memset(buf, 0, NK * 4 * sizeof(Ent));
        for (long i = 0; i < n; i++) {
            Sample *s = &S[i];
            if (s->tid != tids[t]) continue;
            tot++;
            char f0[110], m0[40], f[110], m[40];
            sym_of(s->pc[0], f0, sizeof f0, m0, sizeof m0);
            int waiting = 0;   // libc's own functions have no symbols: a wait shows in the first frames (pthread_cond_wait, futex...)
            for (int j = 0; j < s->n && j < 4 && !waiting; j++) {
                char fj[110], mj[40];
                sym_of(s->pc[j], fj, sizeof fj, mj, sizeof mj);
                waiting = is_wait(fj) && (!strncmp(mj, "libc", 4) || !strncmp(mj, "libpthread", 10) || !strncmp(mj, "libvulkan", 9) || !strncmp(mj, "libSDL", 6));
            }
            if (waiting) {
                bump(&wleaf, f0);
                const char *who = "(no caller)";
                for (int j = 1; j < s->n; j++) {
                    sym_of(s->pc[j], f, sizeof f, m, sizeof m);
                    if (!is_plumbing(m, f)) { who = f; break; }
                }
                char kk[110]; snprintf(kk, sizeof kk, "%s", who);
                bump(&wcall, kk);
            } else {
                busy++;
                bump(&leaf, f0);
                for (int j = 0; j < s->n; j++) {   // inclusive, each function once per sample
                    sym_of(s->pc[j], f, sizeof f, m, sizeof m);
                    int dup = 0;
                    for (int q = 0; q < j; q++) { char g[110], mm[40]; sym_of(s->pc[q], g, sizeof g, mm, sizeof mm); if (!strcmp(g, f)) dup = 1; }
                    if (!dup) bump(&incl, f);
                }
            }
        }
        if (tot < 50) continue;
        char name[32] = "";
        char p[64]; snprintf(p, sizeof p, "/proc/self/task/%d/comm", tids[t]);
        FILE *c = fopen(p, "r");
        if (c) { if (fgets(name, sizeof name, c)) name[strcspn(name, "\n")] = 0; fclose(c); }
        const char *role = tids[t] == (int)prof_replay_tid ? " [REPLAY]" : tids[t] == (int)prof_render_tid ? " [RENDER]" : tids[t] == (int)prof_main_tid ? " [MAIN]" : "";
        OUT("prof: thread %d \"%s\"%s: %ld samples, busy %.0f%%", tids[t], name, role, tot, 100.0 * busy / tot);
        qsort(leaf.e, leaf.n, sizeof(Ent), cmp_ent); qsort(incl.e, incl.n, sizeof(Ent), cmp_ent);
        qsort(wcall.e, wcall.n, sizeof(Ent), cmp_ent);
        if (busy * 20 >= tot)   // only threads that do something
            for (int i = 0; i < 8 && i < leaf.n; i++) OUT("prof:    self %5.1f%%  %s", 100.0 * leaf.e[i].n / tot, leaf.e[i].key);
        if (busy * 20 >= tot)
            for (int i = 0; i < 8 && i < incl.n; i++) OUT("prof:    incl %5.1f%%  %s", 100.0 * incl.e[i].n / tot, incl.e[i].key);
        if (tot - busy > tot / 10)
            for (int i = 0; i < 6 && i < wcall.n; i++) OUT("prof:    wait %5.1f%%  in %s", 100.0 * wcall.e[i].n / tot, wcall.e[i].key);
    }
    free(buf);
    if (fo) fclose(fo);
    rt_log("prof: report written to %s", outfile);
}

static void *sampler(void *arg) {
    (void)arg;
    double start = 10, secs = 30;
    char out[300] = "mkw-prof.txt";
    if (strcmp(spec, "1")) {
        if (sscanf(spec, "%lf,%lf", &start, &secs) != 2 || secs <= 0) { rt_log("prof: MKW_PROFILE=<start s>,<seconds>[,<file>] (or 1)"); return NULL; }
        const char *c2 = strchr(strchr(spec, ',') + 1, ',');
        if (c2 && c2[1]) snprintf(out, sizeof out, "%s", c2 + 1);
    }
    S = calloc(LP_MAX, sizeof *S);
    void *w[4]; backtrace(w, 4);   // loads libgcc's unwinder now, not inside a signal handler
    struct sigaction sa = {.sa_sigaction = on_sig, .sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK};
    sigemptyset(&sa.sa_mask);
    sigaction(LP_SIG, &sa, NULL);
    usleep((useconds_t)(start * 1e6));
    rt_log("prof: sampling every thread for %.0f s", secs);
    long self = (long)syscall(SYS_gettid);
    struct timespec t0, tn;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int tids[512], miss[512], nt = 0;
    unsigned long rounds = 0;
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &tn);
        if ((tn.tv_sec - t0.tv_sec) + (tn.tv_nsec - t0.tv_nsec) / 1e9 >= secs || S_n >= LP_MAX) break;
        if (rounds++ % 64 == 0) {
            DIR *d = opendir("/proc/self/task");
            struct dirent *e;
            nt = 0;
            while (d && (e = readdir(d)) && nt < 512) { long t = atol(e->d_name); if (t > 0 && t != self) { miss[nt] = 0; tids[nt++] = (int)t; } }
            if (d) closedir(d);
        }
        for (int i = 0; i < nt; i++) {
            if (miss[i] >= 3) continue;
            S_ack = 0;
            if (syscall(SYS_tgkill, (long)getpid(), (long)tids[i], LP_SIG)) { miss[i] = 3; continue; }
            struct timespec a, b;
            clock_gettime(CLOCK_MONOTONIC, &a);
            for (;;) {
                if (__atomic_load_n(&S_ack, __ATOMIC_ACQUIRE)) { miss[i] = 0; break; }
                clock_gettime(CLOCK_MONOTONIC, &b);
                if ((b.tv_sec - a.tv_sec) * 1000000000L + (b.tv_nsec - a.tv_nsec) > 300000) { miss[i]++; break; }
                sched_yield();
            }
        }
        usleep(5000);
    }
    signal(LP_SIG, SIG_IGN);
    report(out, secs, rounds);
    done = 1;
    return NULL;
}

int prof_sampler_start(void) {
    const char *v = cfg_get("MKW_PROFILE");
    if (!v || !*v || !strcmp(v, "0")) return 0;
    snprintf(spec, sizeof spec, "%s", v);
    pthread_t th;
    if (pthread_create(&th, NULL, sampler, NULL)) return 0;
    pthread_detach(th);
    started = 1;
    return 0;   // the report is written by the sampler's thread when its window ends
}
void prof_sampler_write(void) { (void)started; (void)done; }
void prof_sampler_frame(uint64_t frame, uint64_t now, uint64_t d) { (void)frame, (void)now, (void)d; }
#endif
