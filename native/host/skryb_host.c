/* skryb_host.dll, one version of Skryb as Skryb.exe and skryb-cli.exe run it (native/host/skryb.c).
 *
 * It lies beside the Python of its version and runs that Python in the process of the program that loaded it, exactly as
 * `pythonw.exe -m skryb` does. So Windows shows "Skryb" with Skryb's icon where it would show "Python". Python is told
 * pythonw.exe is still its interpreter, so whatever starts a copy of it (multiprocessing, anything run through
 * sys.executable) keeps getting the real one and not a second Skryb.
 *
 * On a normal desktop launch (no arguments or --restart, with an existing config.json), it also runs a native fast-path
 * before loading python312.dll:
 *   1. Handles single-instance mutex and second-launch handoff in pure Win32 (~2 ms).
 *   2. Shows the tray icon and installs an early keyboard hook in ~20-40 ms.
 *   3. Kicks off the load of a model of qasr.dll on a background thread at t ~ 3 ms so GPU init and the
 *      transfer of up to 3.8 GiB overlap completely with Python startup.
 * Python claims the mutex, tray, queued hotkey presses, and preloaded GPU engine via exported
 * host functions (skryb/core/host_bridge.py).
 *
 * For skryb-cli.exe it stands in for python.exe the same way, and does nothing else.
 */
#define WIN32_LEAN_AND_MEAN
#include <Python.h>
#include <windows.h>
#include <shellapi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <winreg.h>

#define QASR_SHIPPED_DLL L"Lib\\site-packages\\skryb\\transcription\\qasr.dll"
#define QASR_CUDA_SHIPPED_DLL L"Lib\\site-packages\\skryb\\transcription\\qasr_cuda.dll"
#define ROCM_CORE_BIN L"Lib\\site-packages\\_rocm_sdk_core\\bin" /* in the folder of Skryb.exe, from an install before 0.36 */
#define AMD_RUNTIME L"amd-runtime\\bin" /* among the models: skryb/transcription/amd_runtime.py */
#ifndef SKRYB_VERSION
#define SKRYB_VERSION "not given" /* release/app_exe.py gives it */
#endif

#if PY_VERSION_HEX >> 16 != 0x030C
#error "Name this Python's DLL in load_python() and in release/app_exe.py."
#endif

#define LONGEST_PATH 32768
#define LONGEST_NAME 128

static HINSTANCE this_dll;
static wchar_t beside[LONGEST_PATH + LONGEST_NAME];

/* The full path of `name` in this version's folder, or NULL. */
static const wchar_t *beside_this_dll(const wchar_t *name)
{
    DWORD length = GetModuleFileNameW(this_dll, beside, LONGEST_PATH);
    wchar_t *file = wcsrchr(beside, L'\\');

    if (length == 0 || length >= LONGEST_PATH || file == NULL || wcslen(name) >= LONGEST_NAME)
        return NULL;
    wcscpy(file + 1, name);
    return beside;
}

#define HOST_EXPORT __declspec(dllexport)

#define MUTEX_NAME L"Local\\Skryb"
#define EVENT_ASKED L"Local\\Skryb-launched-again"
#define EVENT_ANSWERED L"Local\\Skryb-launch-answered"
#define REPLACE_WAIT_MS 30000
#define ANSWER_WAIT_MS 20000
#define ASK_AGAIN_MS 500
#define HANDOFF_WAIT_MS 250 /* Windows goes on without a hook that takes 300 ms to answer */

#define WM_EARLY_TRAY (WM_APP + 1)
#define WM_HANDOFF_TRAY (WM_APP + 2)
#define WM_HANDOFF_ALL (WM_APP + 3)
#define WM_HANDOFF_KEYS (WM_APP + 4)
#define ID_EARLY_STATUS 1
#define ID_EARLY_QUIT 2
#define IDI_TRAY_LOADING_DARK 2
#define IDI_TRAY_LOADING_LIGHT 3
#define SKRYB_INPUT_TAG ((ULONG_PTR)0x534B5259)
#define MAX_BINDINGS 8
#define MAX_KEYS_PER_BINDING 6

typedef struct {
    BYTE vks[MAX_KEYS_PER_BINDING];
    int count;
    int is_hold;
    int active;
} EarlyBinding;

typedef void *(*fn_qasr_load_t)(const char *path, char *err, int err_len);
typedef void (*fn_qasr_free_t)(void *engine);

/* The models of qasr.dll, which load while Python comes up: the model's and the engine's name in the settings, the file Python
 * packed and what it begins with, and the functions that load and free it. */
typedef struct {
    const char *model, *engine;
    const wchar_t *packed;
    const char *magic, *load, *free;
} EarlyModel;

static const EarlyModel EARLY_MODELS[] = {
    {"qwen3-asr-1.7b", "native_qwen3_asr",
     L"models--Qwen--Qwen3-ASR-1.7B-hf\\snapshots\\bcd2b5b7f32b480ab5790554cfa8347f246a14f3\\.qasr\\qwen3-asr.bin",
     "QASR0002", "qasr_load", "qasr_free"},
    {"cohere-transcribe-2.0", "native_cohere",
     L"models--CohereLabs--cohere-transcribe-2.0\\snapshots\\e7a14c47621a0b2f905fe22e42f601ac0e218201\\.native-cpu\\cohere.bin",
     "PKCPU002", "ct_open", "ct_close"},
    {"cohere-transcribe-2.0-nano", "native_cohere",
     L"models--CohereLabs--cohere-transcribe-2.0-nano\\snapshots\\d99838e261282b5198596c33d7a106ca66230ff0\\.native-cpu\\cohere.bin",
     "PKCPU002", "ct_open", "ct_close"},
};

static LARGE_INTEGER g_start_qpc;
static LARGE_INTEGER g_qpc_freq;
static LARGE_INTEGER g_early_tray_qpc;

static HANDLE g_host_mutex = NULL;
static volatile LONG g_owns_mutex = 0;

/* Early tray + early keyboard hook state (owned by g_ui_thread). */
static HANDLE g_ui_thread = NULL;
static DWORD g_ui_thread_id = 0;
static HANDLE g_ui_ready_event = NULL;
static HANDLE g_tray_handoff_done = NULL;
static HWND g_early_hwnd = NULL;
static NOTIFYICONDATAW g_early_nid;
static int g_early_tray_added = 0;
static HICON g_early_icon = NULL;
static UINT g_wm_taskbar_created = 0;
static HHOOK g_early_hook = NULL;

static EarlyBinding g_bindings[MAX_BINDINGS];
static int g_binding_count = 0;
static BYTE g_held_vk[256];
static BYTE g_swallowed_vk[256];
static volatile LONG g_early_activations = 0;
static volatile LONG g_early_deactivations = 0;
static volatile LONG g_early_open_settings = 0;

/* Early native qasr.dll preload state (owned by g_qasr_thread until handed to Python). */
static HANDLE g_qasr_thread = NULL;
static HANDLE g_qasr_done_event = NULL;
static CRITICAL_SECTION g_qasr_cs;
static int g_qasr_cs_init = 0;
static char g_qasr_packed_utf8[4096];
static HMODULE g_qasr_dll = NULL;
static void *g_qasr_engine = NULL;
static fn_qasr_free_t g_qasr_free = NULL;
static double g_qasr_load_ms = 0.0;
static int g_qasr_claimed = 0;
static wchar_t g_load_mark[MAX_PATH]; /* there while a model loads: see skryb/transcription/load_mark.py */

static void enable_dpi_awareness(void)
{
    typedef BOOL(WINAPI * SetCtxFn)(HANDLE);
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    SetCtxFn set_ctx = user32 ? (SetCtxFn)GetProcAddress(user32, "SetProcessDpiAwarenessContext") : NULL;
    if (set_ctx) {
        /* DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)-4 */
        set_ctx((HANDLE)(intptr_t)-4);
    }
}

static int env_is_one(const wchar_t *name)
{
    wchar_t buf[16];
    DWORD n = GetEnvironmentVariableW(name, buf, 16);
    return n == 1 && buf[0] == L'1';
}

static int file_exists_w(const wchar_t *path)
{
    DWORD attr = GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static int folder_exists_w(const wchar_t *path)
{
    DWORD attr = GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
}

static int file_has_magic_w(const wchar_t *path, const char *magic, DWORD len)
{
    HANDLE h;
    char buf[16];
    DWORD got = 0;
    BOOL ok;
    if (len > sizeof(buf))
        return 0;
    h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE)
        return 0;
    ok = ReadFile(h, buf, len, &got, NULL);
    CloseHandle(h);
    return ok && got == len && memcmp(buf, magic, len) == 0;
}

static int arch_matches(const char *gfx, const char *expected)
{
    size_t n = strlen(expected);
    return _strnicmp(gfx, expected, n) == 0 && (gfx[n] == '\0' || gfx[n] == ':');
}

/* The chips the engines have code for: NATIVE_GPU_ARCHS in native_engine_dll.py. */
static const char *const NATIVE_CHIPS[] = {
    "gfx1010", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201",
    "sm_61", "sm_75", "sm_86", "sm_87", "sm_89", "sm_120", "sm_121",
};

static int has_native_kernels(const char *gfx)
{
    size_t i;

    for (i = 0; i < sizeof(NATIVE_CHIPS) / sizeof(NATIVE_CHIPS[0]); i++)
        if (arch_matches(gfx, NATIVE_CHIPS[i]))
            return 1;
    return 0;
}

/* `name` beside this DLL, or beside Skryb.exe with `module` NULL. */
static int beside_copy(HINSTANCE module, const wchar_t *name, wchar_t *out, size_t out_cap)
{
    DWORD length = GetModuleFileNameW(module, out, (DWORD)out_cap);
    wchar_t *file = wcsrchr(out, L'\\');
    if (length == 0 || length >= out_cap || file == NULL)
        return 0;
    if ((size_t)(file - out + 1) + wcslen(name) + 1 > out_cap)
        return 0;
    wcscpy(file + 1, name);
    return 1;
}

static int read_small_file_utf8(const wchar_t *path, char *buf, size_t cap, size_t *out_len)
{
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD got = 0;
    BOOL ok;
    if (h == INVALID_HANDLE_VALUE)
        return 0;
    ok = ReadFile(h, buf, (DWORD)(cap - 1), &got, NULL);
    CloseHandle(h);
    if (!ok)
        return 0;
    buf[got] = '\0';
    if (out_len)
        *out_len = (size_t)got;
    return 1;
}

/* Skip whitespace in JSON text. */
static const char *json_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')
        p++;
    return p;
}

/* Parse a simple JSON string starting at opening '"', writing unescaped UTF-8 into `out`. */
static const char *json_read_str(const char *p, char *out, size_t cap)
{
    size_t n = 0;
    if (*p != '"')
        return NULL;
    p++;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) {
            c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
        }
        if (n + 1 < cap)
            out[n++] = c;
    }
    if (*p != '"')
        return NULL;
    out[n] = '\0';
    return p + 1;
}

/* Find the start of a top-level JSON object value for `section` (e.g. "transcription"), returning
 * pointer to '{' and end pointer past matching '}'. */
static int json_find_object(const char *json, const char *section, const char **out_start, const char **out_end)
{
    char needle[64];
    const char *p = json;
    int depth = 0;
    int in_str = 0;

    snprintf(needle, sizeof(needle), "\"%s\"", section);
    while (*p) {
        if (*p == '"' && (p == json || p[-1] != '\\')) {
            if (!in_str && depth == 1 && strncmp(p, needle, strlen(needle)) == 0) {
                const char *after = json_ws(p + strlen(needle));
                if (*after == ':') {
                    after = json_ws(after + 1);
                    if (*after == '{') {
                        const char *q = after;
                        int sub = 0, s_str = 0;
                        while (*q) {
                            if (*q == '"' && (q == after || q[-1] != '\\'))
                                s_str = !s_str;
                            else if (!s_str) {
                                if (*q == '{') sub++;
                                else if (*q == '}') {
                                    sub--;
                                    if (sub == 0) {
                                        *out_start = after;
                                        *out_end = q + 1;
                                        return 1;
                                    }
                                }
                            }
                            q++;
                        }
                    }
                }
            }
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') depth++;
            else if (*p == '}') depth--;
        }
        p++;
    }
    return 0;
}

/* Find a string value for `key` anywhere inside `[start, end)`. */
static int json_find_str_in_range(const char *start, const char *end, const char *key, char *out, size_t cap)
{
    char needle[64];
    size_t nlen;
    const char *p = start;
    int in_str = 0;

    snprintf(needle, sizeof(needle), "\"%s\"", key);
    nlen = strlen(needle);
    while (p < end) {
        if (*p == '"' && (p == start || p[-1] != '\\')) {
            if (!in_str && (size_t)(end - p) >= nlen && strncmp(p, needle, nlen) == 0) {
                const char *after = json_ws(p + nlen);
                if (after < end && *after == ':') {
                    after = json_ws(after + 1);
                    if (after < end && *after == '"')
                        return json_read_str(after, out, cap) != NULL;
                    return 0;
                }
            }
            in_str = !in_str;
        }
        p++;
    }
    return 0;
}

static BYTE vk_from_key_name(const char *name)
{
    if (strcmp(name, "ctrl") == 0 || strcmp(name, "ctrl_l") == 0) return VK_LCONTROL;
    if (strcmp(name, "ctrl_r") == 0) return VK_RCONTROL;
    if (strcmp(name, "alt") == 0 || strcmp(name, "alt_l") == 0) return VK_LMENU;
    if (strcmp(name, "alt_r") == 0) return VK_RMENU;
    if (strcmp(name, "shift") == 0 || strcmp(name, "shift_l") == 0) return VK_LSHIFT;
    if (strcmp(name, "shift_r") == 0) return VK_RSHIFT;
    if (strcmp(name, "cmd") == 0) return VK_LWIN;
    if (strcmp(name, "cmd_r") == 0) return VK_RWIN;
    if (strcmp(name, "space") == 0) return VK_SPACE;
    if (strcmp(name, "semicolon") == 0) return 0xBA;
    if (strcmp(name, "equals") == 0) return 0xBB;
    if (strcmp(name, "comma") == 0) return 0xBC;
    if (strcmp(name, "minus") == 0) return 0xBD;
    if (strcmp(name, "period") == 0) return 0xBE;
    if (strcmp(name, "slash") == 0) return 0xBF;
    if (strcmp(name, "backtick") == 0) return 0xC0;
    if (strcmp(name, "bracket_left") == 0) return 0xDB;
    if (strcmp(name, "backslash") == 0) return 0xDC;
    if (strcmp(name, "bracket_right") == 0) return 0xDD;
    if (strcmp(name, "quote") == 0) return 0xDE;
    if (name[0] == 'f' && name[1] >= '1' && name[1] <= '9') {
        int fn = atoi(name + 1);
        if (fn >= 1 && fn <= 24)
            return (BYTE)(VK_F1 + fn - 1);
    }
    if (name[0] != '\0' && name[1] == '\0') {
        char c = name[0];
        if (c >= 'a' && c <= 'z') return (BYTE)('A' + (c - 'a'));
        if (c >= '0' && c <= '9') return (BYTE)c;
    }
    return 0;
}

static int parse_combo_to_binding(const char *combo, int is_hold, EarlyBinding *out)
{
    char copy[128];
    char *tok, *ctx = NULL;
    size_t i;

    if (strlen(combo) >= sizeof(copy))
        return 0;
    for (i = 0; combo[i]; i++) {
        char c = combo[i];
        copy[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
    }
    copy[i] = '\0';

    memset(out, 0, sizeof(*out));
    out->is_hold = is_hold;
    tok = strtok_s(copy, "+", &ctx);
    while (tok) {
        BYTE vk;
        while (*tok == ' ' || *tok == '\t') tok++;
        while (strlen(tok) > 0 && (tok[strlen(tok) - 1] == ' ' || tok[strlen(tok) - 1] == '\t'))
            tok[strlen(tok) - 1] = '\0';
        vk = vk_from_key_name(tok);
        if (vk == 0 || out->count >= MAX_KEYS_PER_BINDING)
            return 0;
        out->vks[out->count++] = vk;
        tok = strtok_s(NULL, "+", &ctx);
    }
    return out->count > 0;
}

static void parse_dictate_bindings(const char *json)
{
    const char *hk_start = NULL, *hk_end = NULL;
    const char *p;

    g_binding_count = 0;
    if (!json_find_object(json, "hotkey", &hk_start, &hk_end))
        return;
    p = strstr(hk_start, "\"bindings\"");
    if (!p || p >= hk_end)
        return;
    p = strchr(p, '[');
    if (!p || p >= hk_end)
        return;
    p++;
    while (p < hk_end && *p != ']' && g_binding_count < MAX_BINDINGS) {
        const char *obj_start, *obj_end;
        char keys_str[128] = {0}, mode_str[32] = {0}, action_str[32] = {0};
        while (p < hk_end && *p != '{' && *p != ']')
            p++;
        if (p >= hk_end || *p == ']')
            break;
        obj_start = p;
        {
            int d = 0, in_s = 0;
            while (p < hk_end) {
                if (*p == '"' && (p == obj_start || p[-1] != '\\')) in_s = !in_s;
                else if (!in_s) {
                    if (*p == '{') d++;
                    else if (*p == '}') {
                        d--;
                        if (d == 0) { p++; break; }
                    }
                }
                p++;
            }
            obj_end = p;
        }
        if (json_find_str_in_range(obj_start, obj_end, "action", action_str, sizeof(action_str)) &&
            strcmp(action_str, "dictate") == 0 &&
            json_find_str_in_range(obj_start, obj_end, "keys", keys_str, sizeof(keys_str))) {
            int is_hold = 0;
            if (json_find_str_in_range(obj_start, obj_end, "mode", mode_str, sizeof(mode_str)))
                is_hold = (strcmp(mode_str, "hold") == 0);
            if (parse_combo_to_binding(keys_str, is_hold, &g_bindings[g_binding_count]))
                g_binding_count++;
        }
    }
}

static void record_running_pid(const wchar_t *appdata)
{
    wchar_t pid_path[MAX_PATH];
    FILETIME created, exited, kernel, user;
    ULONGLONG ticks;
    char text[64];
    int n;
    HANDLE h;
    DWORD written = 0;

    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        return;
    ticks = (((ULONGLONG)created.dwHighDateTime) << 32) | created.dwLowDateTime;
    n = snprintf(text, sizeof(text), "%lu %llu", (unsigned long)GetCurrentProcessId(), (unsigned long long)ticks);
    if (n <= 0)
        return;
    if (_snwprintf(pid_path, MAX_PATH, L"%s\\Skryb\\running.pid", appdata) < 0)
        return;
    /* Shared, or Windows refuses it while another launch reads the number of the copy before this one. */
    h = CreateFileW(pid_path, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        WriteFile(h, text, (DWORD)n, &written, NULL);
        CloseHandle(h);
    }
}

/* One look at the mutex: 1 when no other copy had it and this one now does, 0 when another has it, -1 when Windows gives none. */
static int take_free_lock(const wchar_t *appdata)
{
    HANDLE m = CreateMutexW(NULL, FALSE, MUTEX_NAME);
    if (!m)
        return -1;
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(m);
        return 0;
    }
    g_host_mutex = m;
    InterlockedExchange(&g_owns_mutex, 1);
    record_running_pid(appdata);
    return 1;
}

/* Acquire the single-instance mutex in pure C. Returns:
 *   1 -> mutex acquired (we are the primary instance)
 *   0 -> another running copy answered our signal (caller should exit 0 immediately!)
 *  -1 -> fall through to Python (e.g. stuck copy that didn't answer)
 */
static int try_take_instance_lock(const wchar_t *appdata, int restarting)
{
    ULONGLONG deadline = GetTickCount64() + (restarting ? REPLACE_WAIT_MS : 0);
    for (;;) {
        int taken = take_free_lock(appdata);
        if (taken != 0)
            return taken;
        if (!restarting) {
            HANDLE asked = CreateEventW(NULL, FALSE, FALSE, EVENT_ASKED);
            HANDLE answered = CreateEventW(NULL, FALSE, FALSE, EVENT_ANSWERED);
            DWORD w = WAIT_FAILED;
            if (asked && answered) {
                int waited;
                ResetEvent(answered);
                /* Again and again, as one answer frees only one of several launches that ask in the same moment. A copy that is
                 * closing answers none, and its place is free once it is gone. */
                for (waited = 0; w != WAIT_OBJECT_0 && taken == 0 && waited < ANSWER_WAIT_MS; waited += ASK_AGAIN_MS) {
                    SetEvent(asked);
                    w = WaitForSingleObject(answered, ASK_AGAIN_MS);
                    if (w != WAIT_OBJECT_0)
                        taken = take_free_lock(appdata);
                }
                if (w != WAIT_OBJECT_0)
                    ResetEvent(asked);
            }
            if (asked) CloseHandle(asked);
            if (answered) CloseHandle(answered);
            return w == WAIT_OBJECT_0 ? 0 : taken != 0 ? taken : -1;
        }
        if (GetTickCount64() >= deadline)
            return -1;
        Sleep(50);
    }
}

static void send_menu_mask_key(void)
{
    INPUT inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].type = INPUT_KEYBOARD;
    inputs[0].ki.wVk = 0xFF;
    inputs[0].ki.dwExtraInfo = SKRYB_INPUT_TAG;
    inputs[1].type = INPUT_KEYBOARD;
    inputs[1].ki.wVk = 0xFF;
    inputs[1].ki.dwFlags = KEYEVENTF_KEYUP;
    inputs[1].ki.dwExtraInfo = SKRYB_INPUT_TAG;
    SendInput(2, inputs, sizeof(INPUT));
}

static LRESULT CALLBACK early_kbd_hook_proc(int code, WPARAM wparam, LPARAM lparam)
{
    if (code == HC_ACTION) {
        const KBDLLHOOKSTRUCT *ks = (const KBDLLHOOKSTRUCT *)lparam;
        DWORD vk = ks->vkCode;
        int is_down = (wparam == WM_KEYDOWN || wparam == WM_SYSKEYDOWN);
        int is_up = (wparam == WM_KEYUP || wparam == WM_SYSKEYUP);

        if ((is_down || is_up) && vk > 0 && vk < 255 && vk != 0xE7 && ks->dwExtraInfo != SKRYB_INPUT_TAG) {
            if (is_down) {
                int was_held = g_held_vk[vk];
                g_held_vk[vk] = 1;
                if (g_swallowed_vk[vk])
                    return 1;
                if (!was_held) {
                    int b, k, matched = 0;
                    for (b = 0; b < g_binding_count; b++) {
                        EarlyBinding *bind = &g_bindings[b];
                        int contains_vk = 0, all_down = 1;
                        for (k = 0; k < bind->count; k++) {
                            if (bind->vks[k] == (BYTE)vk)
                                contains_vk = 1;
                            if (!g_held_vk[bind->vks[k]])
                                all_down = 0;
                        }
                        if (contains_vk && all_down) {
                            matched = 1;
                            if (!bind->active) {
                                bind->active = 1;
                                InterlockedIncrement(&g_early_activations);
                            } else if (!bind->is_hold) {
                                bind->active = 0;
                                InterlockedIncrement(&g_early_deactivations);
                            }
                        }
                    }
                    if (matched) {
                        g_swallowed_vk[vk] = 1;
                        if (g_held_vk[VK_LMENU] || g_held_vk[VK_RMENU] || g_held_vk[VK_LWIN] || g_held_vk[VK_RWIN])
                            send_menu_mask_key();
                        return 1;
                    }
                }
            } else {
                int b, k;
                g_held_vk[vk] = 0;
                for (b = 0; b < g_binding_count; b++) {
                    EarlyBinding *bind = &g_bindings[b];
                    if (bind->is_hold && bind->active) {
                        for (k = 0; k < bind->count; k++) {
                            if (bind->vks[k] == (BYTE)vk) {
                                bind->active = 0;
                                InterlockedIncrement(&g_early_deactivations);
                                break;
                            }
                        }
                    }
                }
                if (g_swallowed_vk[vk]) {
                    g_swallowed_vk[vk] = 0;
                    return 1;
                }
            }
        }
    }
    return CallNextHookEx(g_early_hook, code, wparam, lparam);
}

static void take_early_hook_out(void)
{
    if (g_early_hook) {
        UnhookWindowsHookEx(g_early_hook);
        g_early_hook = NULL;
    }
}

static void delete_early_tray_icon(void)
{
    if (g_early_tray_added) {
        Shell_NotifyIconW(NIM_DELETE, &g_early_nid);
        g_early_tray_added = 0;
    }
    if (g_early_icon) {
        DestroyIcon(g_early_icon);
        g_early_icon = NULL;
    }
}

static LRESULT CALLBACK early_tray_wndproc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam)
{
    if (msg == WM_EARLY_TRAY) {
        UINT mouse = (UINT)(lparam & 0xFFFF);
        if (mouse == WM_RBUTTONUP || mouse == WM_CONTEXTMENU) {
            HMENU menu = CreatePopupMenu();
            if (menu) {
                POINT pt;
                UINT cmd;
                AppendMenuW(menu, MF_STRING | MF_GRAYED, ID_EARLY_STATUS, L"Starting Skryb\x2026");
                AppendMenuW(menu, MF_SEPARATOR, 0, NULL);
                AppendMenuW(menu, MF_STRING, ID_EARLY_QUIT, L"Quit");
                GetCursorPos(&pt);
                SetForegroundWindow(hwnd);
                cmd = (UINT)TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD, pt.x, pt.y, 0, hwnd, NULL);
                DestroyMenu(menu);
                if (cmd == ID_EARLY_QUIT) {
                    delete_early_tray_icon();
                    TerminateProcess(GetCurrentProcess(), 0);
                }
            }
            return 0;
        }
        if (mouse == WM_LBUTTONUP) {
            InterlockedExchange(&g_early_open_settings, 1);
            return 0;
        }
        return 0;
    }
    if (g_wm_taskbar_created && msg == g_wm_taskbar_created) {
        if (g_early_tray_added)
            Shell_NotifyIconW(NIM_ADD, &g_early_nid);
        return 0;
    }
    if (msg == WM_HANDOFF_TRAY) {
        delete_early_tray_icon();
        if (g_tray_handoff_done)
            SetEvent(g_tray_handoff_done);
        return 0;
    }
    if (msg == WM_HANDOFF_KEYS) {
        take_early_hook_out();
        return 0;
    }
    if (msg == WM_HANDOFF_ALL) {
        delete_early_tray_icon();
        take_early_hook_out();
        DestroyWindow(hwnd);
        g_early_hwnd = NULL;
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

static int taskbar_uses_light_theme(void)
{
    DWORD value = 1;
    DWORD size = sizeof(value);
    LONG rc = RegGetValueW(
        HKEY_CURRENT_USER,
        L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
        L"SystemUsesLightTheme",
        RRF_RT_REG_DWORD,
        NULL,
        &value,
        &size);
    if (rc != ERROR_SUCCESS)
        return 1;
    return value != 0;
}

static DWORD WINAPI early_ui_thread_proc(LPVOID unused)
{
    HINSTANCE hinst = this_dll;
    WNDCLASSW wc;
    MSG msg;
    int vk;
    (void)unused;

    g_wm_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");
    memset(&wc, 0, sizeof(wc));
    wc.lpfnWndProc = early_tray_wndproc;
    wc.hInstance = hinst;
    wc.lpszClassName = L"SkrybEarlyTray";
    RegisterClassW(&wc);

    g_early_hwnd = CreateWindowExW(WS_EX_TOOLWINDOW, L"SkrybEarlyTray", L"Skryb", 0, 0, 0, 0, 0, NULL, NULL, hinst,
                                   NULL);
    if (g_early_hwnd) {
        UINT icon_id = taskbar_uses_light_theme() ? IDI_TRAY_LOADING_LIGHT : IDI_TRAY_LOADING_DARK;
        g_early_icon = (HICON)LoadImageW(hinst, MAKEINTRESOURCEW(icon_id), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON),
                                         GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR);
        if (g_early_icon) {
            memset(&g_early_nid, 0, sizeof(g_early_nid));
            g_early_nid.cbSize = sizeof(g_early_nid);
            g_early_nid.hWnd = g_early_hwnd;
            g_early_nid.uID = 1;
            g_early_nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            g_early_nid.uCallbackMessage = WM_EARLY_TRAY;
            g_early_nid.hIcon = g_early_icon;
            wcsncpy(g_early_nid.szTip, L"Skryb - Loading the model\x2026", 127);
            if (Shell_NotifyIconW(NIM_ADD, &g_early_nid)) {
                g_early_tray_added = 1;
                QueryPerformanceCounter(&g_early_tray_qpc);
            }
        }
    }
    if (g_binding_count > 0) {
        g_early_hook = SetWindowsHookExW(WH_KEYBOARD_LL, early_kbd_hook_proc, hinst, 0);
        /* What is down already only repeats from here on. Taken for a press, Windows would never hear that key come up. */
        for (vk = 8; vk < 255; vk++)
            if (GetAsyncKeyState(vk) & 0x8000)
                g_held_vk[vk] = 1;
    }

    if (g_ui_ready_event)
        SetEvent(g_ui_ready_event);

    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    take_early_hook_out();
    delete_early_tray_icon();
    return 0;
}

typedef struct {
    const EarlyModel *model;
    wchar_t dll_path[MAX_PATH];
    wchar_t rocm_bin[MAX_PATH];
    char packed_utf8[4096];
} QasrPreloadArgs;

/* _amds_runtime in driver_hardware_detector.py, which says why the compiler goes first. */
static void add_rocm_runtime(const wchar_t *folder)
{
    wchar_t compiler[MAX_PATH];
    WIN32_FIND_DATAW found;
    HANDLE search;

    AddDllDirectory(folder);
    if (_snwprintf(compiler, MAX_PATH, L"%s\\amd_comgr*.dll", folder) < 0)
        return;
    search = FindFirstFileW(compiler, &found);
    if (search == INVALID_HANDLE_VALUE)
        return;
    FindClose(search);
    LoadLibraryExW(found.cFileName, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

static DWORD WINAPI qasr_preload_thread_proc(LPVOID param)
{
    QasrPreloadArgs *args = (QasrPreloadArgs *)param;
    HMODULE dll = NULL;
    void *engine = NULL;
    fn_qasr_load_t fn_load = NULL;
    fn_qasr_free_t fn_free = NULL;
    LARGE_INTEGER t0, t1;
    char err[512] = {0};
    FILE *mark = _wfopen(g_load_mark, L"w");

    if (mark) {
        fprintf(mark, "%lu\n", GetCurrentProcessId());
        fclose(mark);
    }
    QueryPerformanceCounter(&t0);
    if (args->rocm_bin[0])
        add_rocm_runtime(args->rocm_bin);
    dll = LoadLibraryExW(args->dll_path, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    if (dll) {
        fn_load = (fn_qasr_load_t)GetProcAddress(dll, args->model->load);
        fn_free = (fn_qasr_free_t)GetProcAddress(dll, args->model->free);
        if (fn_load && fn_free)
            engine = fn_load(args->packed_utf8, err, sizeof(err));
    }
    QueryPerformanceCounter(&t1);
    DeleteFileW(g_load_mark);

    EnterCriticalSection(&g_qasr_cs);
    if (engine) {
        g_qasr_dll = dll;
        g_qasr_engine = engine;
        g_qasr_free = fn_free;
        g_qasr_load_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)g_qpc_freq.QuadPart;
    } else if (dll) {
        FreeLibrary(dll);
    }
    LeaveCriticalSection(&g_qasr_cs);

    free(args);
    if (g_qasr_done_event)
        SetEvent(g_qasr_done_event);
    return 0;
}

static const EarlyModel *early_model(const char *name)
{
    size_t i;

    for (i = 0; i < sizeof(EARLY_MODELS) / sizeof(EARLY_MODELS[0]); i++)
        if (strcmp(name, EARLY_MODELS[i].model) == 0)
            return &EARLY_MODELS[i];
    return NULL;
}

/* use_card in driver_hardware_detector.py: show the whole process one card, unless the user has made a list. */
static void show_only_card(const char *device)
{
    char list[64] = {0};
    BOOL users_own = GetEnvironmentVariableA("HIP_VISIBLE_DEVICES", list, sizeof(list)) && strstr(list, ",skryb") == NULL;

    if (device[0] && !users_own && snprintf(list, sizeof(list), "%s,skryb", device) > 0)
        SetEnvironmentVariableA("HIP_VISIBLE_DEVICES", list);
}

static void maybe_start_qasr_preload(const wchar_t *appdata, const char *cfg_json)
{
    const char *tr_s = NULL, *tr_e = NULL, *hw_s = NULL, *hw_e = NULL;
    char model[64] = {0}, engine[64] = "auto", mode[32] = "batch", lang[32] = "en";
    char hw_kind[32] = {0}, gfx[32] = {0}, checked_by[32] = {0}, hip_runtime[16] = {0}, hip_device[8] = {0};
    wchar_t models_root[MAX_PATH] = {0};
    wchar_t packed_w[MAX_PATH] = {0};
    wchar_t dll_w[MAX_PATH] = {0};
    wchar_t rocm_w[MAX_PATH] = {0};
    int is_cuda = 0;
    const EarlyModel *early;
    QasrPreloadArgs *args;

    if (env_is_one(L"SKRYB_NO_HOST_PRELOAD"))
        return;
    if (!json_find_object(cfg_json, "transcription", &tr_s, &tr_e))
        return;
    if (!json_find_str_in_range(tr_s, tr_e, "model_size", model, sizeof(model)))
        return;
    early = early_model(model);
    if (early == NULL)
        return;
    json_find_str_in_range(tr_s, tr_e, "engine", engine, sizeof(engine));
    if (strcmp(engine, "auto") != 0 && strcmp(engine, early->engine) != 0)
        return;
    json_find_str_in_range(tr_s, tr_e, "mode", mode, sizeof(mode));
    if (strcmp(mode, "batch") != 0)
        return;
    json_find_str_in_range(tr_s, tr_e, "language", lang, sizeof(lang));
    if (lang[0] == '\0' || strcmp(lang, "auto") == 0)
        return;

    if (!json_find_object(cfg_json, "hardware", &hw_s, &hw_e))
        return;
    if (!json_find_str_in_range(hw_s, hw_e, "kind", hw_kind, sizeof(hw_kind)))
        return;
    if (!json_find_str_in_range(hw_s, hw_e, "gfx_arch", gfx, sizeof(gfx)))
        return;
    is_cuda = strcmp(hw_kind, "nvidia_cuda") == 0;
    if (!has_native_kernels(gfx) || (!is_cuda && strcmp(hw_kind, "amd_rocm") != 0))
        return;
    /* After an update Python tries the card first, in a process that can crash without taking this one along. */
    json_find_str_in_range(hw_s, hw_e, "checked_by", checked_by, sizeof(checked_by));
    if (strcmp(checked_by, SKRYB_VERSION) != 0)
        return;

    if (GetEnvironmentVariableW(L"HF_HUB_CACHE", models_root, MAX_PATH) == 0) {
        if (_snwprintf(models_root, MAX_PATH, L"%s\\Skryb\\models", appdata) < 0)
            return;
    }
    if (_snwprintf(packed_w, MAX_PATH, L"%s\\%s", models_root, early->packed) < 0)
        return;
    if (!file_has_magic_w(packed_w, early->magic, 8))
        return;

    if (GetEnvironmentVariableW(is_cuda ? L"QASR_CUDA_DLL" : L"QASR_DLL", dll_w, MAX_PATH) == 0) {
        if (!beside_copy(this_dll, is_cuda ? QASR_CUDA_SHIPPED_DLL : QASR_SHIPPED_DLL, dll_w, MAX_PATH))
            return;
    }
    if (!file_exists_w(dll_w))
        return;

    if (_snwprintf(g_load_mark, MAX_PATH, L"%s\\Skryb\\model-loading", appdata) < 0 || file_exists_w(g_load_mark))
        return; /* loading a model ended the last start: Python counts those and decides about the card */

    /* AMD's runtime from the graphics driver is in System32, where Windows looks for it by itself. */
    json_find_str_in_range(hw_s, hw_e, "hip_runtime", hip_runtime, sizeof(hip_runtime));
    json_find_str_in_range(hw_s, hw_e, "hip_device", hip_device, sizeof(hip_device));
    if (!is_cuda && strcmp(hip_runtime, "driver") != 0 && !(beside_copy(NULL, ROCM_CORE_BIN, rocm_w, MAX_PATH) && folder_exists_w(rocm_w))
        && !(_snwprintf(rocm_w, MAX_PATH, L"%s\\%s", models_root, AMD_RUNTIME) > 0 && folder_exists_w(rocm_w)))
        return;
    show_only_card(hip_device);

    args = (QasrPreloadArgs *)calloc(1, sizeof(QasrPreloadArgs));
    if (!args)
        return;
    args->model = early;
    wcsncpy(args->dll_path, dll_w, MAX_PATH - 1);
    wcsncpy(args->rocm_bin, rocm_w, MAX_PATH - 1);
    if (WideCharToMultiByte(CP_UTF8, 0, packed_w, -1, args->packed_utf8, sizeof(args->packed_utf8), NULL, NULL) <= 0) {
        free(args);
        return;
    }
    {
        char *ch;
        for (ch = args->packed_utf8; *ch; ch++)
            if (*ch == '/') *ch = '\\';
    }
    strncpy(g_qasr_packed_utf8, args->packed_utf8, sizeof(g_qasr_packed_utf8) - 1);
    /* So AMD's runtime gives the memory back when the model rests: see _apply_torch_env_overrides in __main__.py. */
    SetEnvironmentVariableW(L"GPU_RESOURCE_CACHE_SIZE", L"0");
    InitializeCriticalSection(&g_qasr_cs);
    g_qasr_cs_init = 1;
    g_qasr_done_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    g_qasr_thread = CreateThread(NULL, 0, qasr_preload_thread_proc, args, 0, NULL);
    if (!g_qasr_thread) {
        free(args);
        if (g_qasr_done_event) SetEvent(g_qasr_done_event);
    }
}

static void shutdown_fastpath(void)
{
    if (g_ui_thread) {
        if (g_ui_ready_event)
            WaitForSingleObject(g_ui_ready_event, 2000);
        if (g_early_hwnd) {
            PostMessageW(g_early_hwnd, WM_CANCELMODE, 0, 0);
            PostMessageW(g_early_hwnd, WM_HANDOFF_ALL, 0, 0);
        } else if (g_ui_thread_id)
            PostThreadMessageW(g_ui_thread_id, WM_QUIT, 0, 0);
        WaitForSingleObject(g_ui_thread, 2000);
        CloseHandle(g_ui_thread);
        g_ui_thread = NULL;
    }
    if (g_ui_ready_event) { CloseHandle(g_ui_ready_event); g_ui_ready_event = NULL; }
    if (g_tray_handoff_done) { CloseHandle(g_tray_handoff_done); g_tray_handoff_done = NULL; }

    if (g_qasr_thread) {
        WaitForSingleObject(g_qasr_thread, 5000);
        CloseHandle(g_qasr_thread);
        g_qasr_thread = NULL;
    }
    if (g_qasr_cs_init) {
        EnterCriticalSection(&g_qasr_cs);
        if (g_qasr_engine && !g_qasr_claimed && g_qasr_free) {
            g_qasr_free(g_qasr_engine);
            g_qasr_engine = NULL;
        }
        LeaveCriticalSection(&g_qasr_cs);
    }
    if (g_host_mutex) {
        CloseHandle(g_host_mutex);
        g_host_mutex = NULL;
        InterlockedExchange(&g_owns_mutex, 0);
    }
}

/* --- Exported C bridge called by skryb/core/host_bridge.py --- */

HOST_EXPORT int64_t skryb_host_start_qpc(void) { return g_start_qpc.QuadPart; }
HOST_EXPORT int64_t skryb_host_qpc_freq(void) { return g_qpc_freq.QuadPart; }
HOST_EXPORT int64_t skryb_host_early_tray_qpc(void) { return g_early_tray_qpc.QuadPart; }
HOST_EXPORT int skryb_host_owns_mutex(void) { return (int)InterlockedCompareExchange(&g_owns_mutex, 0, 0); }

HOST_EXPORT void skryb_host_release_mutex(void)
{
    if (g_host_mutex) {
        CloseHandle(g_host_mutex);
        g_host_mutex = NULL;
        InterlockedExchange(&g_owns_mutex, 0);
    }
}

HOST_EXPORT void skryb_host_handoff_tray(void)
{
    if (!g_ui_thread)
        return;
    if (g_ui_ready_event)
        WaitForSingleObject(g_ui_ready_event, 2000);
    if (g_early_hwnd && g_tray_handoff_done) {
        ResetEvent(g_tray_handoff_done);
        PostMessageW(g_early_hwnd, WM_CANCELMODE, 0, 0);
        PostMessageW(g_early_hwnd, WM_HANDOFF_TRAY, 0, 0);
        WaitForSingleObject(g_tray_handoff_done, 2000);
    }
}

/* Python's hook is in, and decides on no key until this returns. The early one goes out, after the key it may still be asked
 * about, so each key is heard by one of the two and by one only. Gives the keys of a dictation shortcut that are down: of one that
 * began a dictation, which is Python's to begin then, or else of the one with the most, for the next key to complete. The one
 * kept from other programs comes last, so that Python goes on with the same one. Returns how many. */
HOST_EXPORT int skryb_host_handoff_keys(int *out_vks)
{
    const EarlyBinding *pressed = NULL;
    DWORD_PTR unused;
    int b, k, kept_back, most = 0, count = 0;

    if (!g_early_hwnd || !SendMessageTimeoutW(g_early_hwnd, WM_HANDOFF_KEYS, 0, 0, SMTO_BLOCK, HANDOFF_WAIT_MS, &unused))
        return 0;
    for (b = 0; b < g_binding_count; b++) {
        const EarlyBinding *bind = &g_bindings[b];
        int all, down = 0;
        for (k = 0; k < bind->count; k++)
            down += g_held_vk[bind->vks[k]];
        all = down == bind->count;
        if (all && !bind->active)
            return 0; /* down since before Skryb, or pressed once more to end it: from here on it only repeats */
        if (all || down > most) {
            most = down;
            pressed = bind;
        }
        if (all) {
            InterlockedExchange(&g_early_activations, 0);
            break;
        }
    }
    for (kept_back = 0; pressed && kept_back <= 1; kept_back++)
        for (k = 0; k < pressed->count; k++)
            if (g_held_vk[pressed->vks[k]] && g_swallowed_vk[pressed->vks[k]] == kept_back)
                out_vks[count++] = pressed->vks[k];
    return count;
}

HOST_EXPORT int skryb_host_handoff_hotkey(int *out_activations, int *out_deactivations, int *out_open_settings)
{
    int had_ui = (g_ui_thread != NULL);
    int b;
    if (g_ui_thread) {
        if (g_ui_ready_event)
            WaitForSingleObject(g_ui_ready_event, 2000);
        if (g_early_hwnd) {
            PostMessageW(g_early_hwnd, WM_CANCELMODE, 0, 0);
            PostMessageW(g_early_hwnd, WM_HANDOFF_ALL, 0, 0);
        } else if (g_ui_thread_id)
            PostThreadMessageW(g_ui_thread_id, WM_QUIT, 0, 0);
        WaitForSingleObject(g_ui_thread, 2000);
        CloseHandle(g_ui_thread);
        g_ui_thread = NULL;
    }
    /* Nobody would hear the end of a hold that Python doesn't know by now, so it counts as let go. */
    for (b = 0; b < g_binding_count; b++) {
        if (g_bindings[b].is_hold && g_bindings[b].active)
            InterlockedIncrement(&g_early_deactivations);
        g_bindings[b].active = 0;
    }
    if (out_activations) *out_activations = (int)InterlockedExchange(&g_early_activations, 0);
    if (out_deactivations) *out_deactivations = (int)InterlockedExchange(&g_early_deactivations, 0);
    if (out_open_settings) *out_open_settings = (int)InterlockedExchange(&g_early_open_settings, 0);
    return had_ui;
}

HOST_EXPORT int skryb_host_take_preloaded_qasr(const char *expected_packed_utf8, void **out_dll, void **out_engine,
                                               double *out_load_ms)
{
    int taken = 0;
    if (!g_qasr_done_event || !expected_packed_utf8 || !g_qasr_cs_init)
        return 0;
    if (_stricmp(g_qasr_packed_utf8, expected_packed_utf8) != 0)
        return 0;
    WaitForSingleObject(g_qasr_done_event, INFINITE);
    EnterCriticalSection(&g_qasr_cs);
    if (g_qasr_engine && !g_qasr_claimed) {
        g_qasr_claimed = 1;
        if (out_dll) *out_dll = (void *)g_qasr_dll;
        if (out_engine) *out_engine = g_qasr_engine;
        if (out_load_ms) *out_load_ms = g_qasr_load_ms;
        g_qasr_engine = NULL;
        taken = 1;
    }
    LeaveCriticalSection(&g_qasr_cs);
    return taken;
}

/* Returns 0 to exit immediately (second launch answered), 1 to continue into Python. */
static int start_native_fastpath(int argc, wchar_t **argv)
{
    int restarting = 0;
    wchar_t appdata[MAX_PATH] = {0};
    wchar_t cfg_path[MAX_PATH] = {0};
    char cfg_json[65536];
    int lock_rc;

    if (env_is_one(L"SKRYB_NO_HOST_FASTPATH"))
        return 1;
    if (argc == 2 && wcscmp(argv[1], L"--restart") == 0)
        restarting = 1;
    else if (argc != 1)
        return 1;

    if (GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH) == 0)
        return 1;
    if (_snwprintf(cfg_path, MAX_PATH, L"%s\\Skryb\\config.json", appdata) < 0)
        return 1;
    if (!read_small_file_utf8(cfg_path, cfg_json, sizeof(cfg_json), NULL))
        return 1;

    lock_rc = try_take_instance_lock(appdata, restarting);
    if (lock_rc == 0)
        return 0;
    if (lock_rc < 0)
        return 1;

    parse_dictate_bindings(cfg_json);
    g_ui_ready_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    g_tray_handoff_done = CreateEventW(NULL, TRUE, FALSE, NULL);
    g_ui_thread = CreateThread(NULL, 0, early_ui_thread_proc, NULL, 0, &g_ui_thread_id);

    maybe_start_qasr_preload(appdata, cfg_json);
    return 1;
}

/* Python's DLLs, from this folder. By name alone Windows would take one beside Skryb.exe, where those of 0.35 may still be:
 * the extension modules ask for vcruntime140_1.dll, and the first call into Python for python312.dll. */
static void load_python(void)
{
    static const wchar_t *const dlls[] = {L"vcruntime140.dll", L"vcruntime140_1.dll", L"python312.dll"};
    size_t i;

    for (i = 0; i < sizeof(dlls) / sizeof(dlls[0]); i++) {
        const wchar_t *dll = beside_this_dll(dlls[i]);
        if (dll != NULL)
            LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
}

static int run_skryb(int argc, wchar_t **argv, int console)
{
    const wchar_t *interpreter;
    wchar_t **arguments = calloc((size_t)argc + 2, sizeof(wchar_t *));
    PyConfig config;
    PyStatus status;
    int at;
    int rc;

    load_python();
    interpreter = beside_this_dll(console ? L"python.exe" : L"pythonw.exe");
    if (interpreter == NULL || arguments == NULL || argc < 1)
        return 1;

    arguments[0] = argv[0];
    arguments[1] = L"-m";
    arguments[2] = L"skryb";
    for (at = 1; at < argc; at++)
        arguments[at + 2] = argv[at];

    PyConfig_InitPythonConfig(&config);
    status = PyConfig_SetString(&config, &config.executable, interpreter);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetArgv(&config, argc + 2, arguments);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        Py_ExitStatusException(status);
    rc = Py_RunMain();
    if (!console)
        shutdown_fastpath();
    return rc;
}

/* What Skryb.exe and skryb-cli.exe call. `started` is when the program began (QueryPerformanceCounter). */
HOST_EXPORT int skryb_host_run(int argc, wchar_t **argv, int console, LONGLONG started)
{
    QueryPerformanceFrequency(&g_qpc_freq);
    g_start_qpc.QuadPart = started;
    if (!console) {
        enable_dpi_awareness();
        if (!start_native_fastpath(argc, argv))
            return 0;
    }
    return run_skryb(argc, argv, console);
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH)
        this_dll = instance;
    return TRUE;
}
