/* Skryb.exe and skryb-cli.exe, the programs an installed Skryb is started by.
 *
 * Setup puts every version into a folder of its own beside them, such as 0.36.0. These two stay where and what they are, so
 * shortcuts, Skryb's place on the taskbar and by the clock, and the agents that start `skryb mcp` never notice an update.
 * All they do is run the right folder: starts.txt, one folder up, names it, and in its second line the version before it.
 *
 * A new version that a virus scanner, a power cut or a mistake of ours keeps from starting must not leave a PC without Skryb.
 * So its first start leaves the file "tried" in its folder, and once it is up it writes "works" there
 * (crates/update/src/installed_versions.rs). With the first and not the second, the version before it is started.
 *
 * Up to 0.35 everything was in this one folder. As the version before an update, that Skryb is run by its pythonw.exe.
 *
 * With --settings-window this is the settings window, a second process of the same program, which is what Task Manager takes
 * for one "Skryb". It loads the window of the version that asks for it and nothing else.
 *
 * SKRYB_CONSOLE builds skryb-cli.exe, which keeps the terminal. build.py builds both, without a DLL of the installed folders:
 * they are found first. The versions up to 0.42 are Python, and the ones after it Rust (crates/host).
 */
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define EVERYTHING_IN_ONE L"python" /* the folder of these programs, and of all of Skryb up to 0.35 */
#define SETTINGS_WINDOW_FLAG L"--settings-window"
#define FROM_FLAG L"--from"
#define SETTINGS_WINDOW_DLL L"\\Lib\\site-packages\\skryb\\ui-bin\\skryb_ui.dll"
#define LONGEST_PATH 32768
#define LONGEST_NAME 64
#define LONGEST_REST 128

#ifdef SKRYB_CONSOLE
#define INTERPRETER L"\\python.exe"
#define CONSOLE 1
#else
#define INTERPRETER L"\\pythonw.exe"
#define CONSOLE 0
#endif

typedef int (*run_version)(int argc, wchar_t **argv, int console, LONGLONG started);

static wchar_t path[LONGEST_PATH + LONGEST_NAME + LONGEST_REST];
static size_t app_length; /* of the folder Skryb is installed in, with its last backslash, at the start of `path` */

/* The full path of `rest` in one of the installed folders. The next call overwrites it. */
static const wchar_t *in_folder(const wchar_t *folder, const wchar_t *rest)
{
    wcscpy(path + app_length, folder);
    wcscat(path, rest);
    return path;
}

static int find_app(void)
{
    DWORD length = GetModuleFileNameW(NULL, path, LONGEST_PATH);
    wchar_t *end = NULL;

    if (length > 0 && length < LONGEST_PATH && (end = wcsrchr(path, L'\\')) != NULL) {
        *end = L'\0';
        end = wcsrchr(path, L'\\');
    }
    app_length = end == NULL ? 0 : (size_t)(end - path) + 1;
    return end != NULL;
}

static int exists(const wchar_t *folder, const wchar_t *rest)
{
    return GetFileAttributesW(in_folder(folder, rest)) != INVALID_FILE_ATTRIBUTES;
}

/* The first two lines of starts.txt. A name is one folder beside this one, or the line counts as empty. */
static void read_starts(wchar_t names[2][LONGEST_NAME])
{
    char text[4 * LONGEST_NAME] = {0};
    DWORD length = 0;
    HANDLE file = CreateFileW(in_folder(L"starts.txt", L""), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, 0, NULL);
    const char *at = text;
    int line;

    names[0][0] = names[1][0] = L'\0';
    if (file == INVALID_HANDLE_VALUE)
        return;
    ReadFile(file, text, sizeof(text) - 1, &length, NULL);
    CloseHandle(file);
    for (line = 0; line < 2; line++) {
        size_t n = strspn(at, "abcdefghijklmnopqrstuvwxyz0123456789.");
        size_t i;

        if (n > 0 && n < LONGEST_NAME && at[0] != '.' && (at[n] == '\0' || at[n] == '\r' || at[n] == '\n'))
            for (i = 0; i <= n; i++)
                names[line][i] = i < n ? (wchar_t)at[i] : L'\0';
        at += strcspn(at, "\n");
        at += *at == '\n';
    }
}

/* Whether a program that is running has made this mutex. */
static int is_made(const wchar_t *mutex)
{
    HANDLE made = OpenMutexW(SYNCHRONIZE, FALSE, mutex);

    if (made != NULL)
        CloseHandle(made);
    return made != NULL;
}

/* Whether the newest version was started before and didn't come up. `starts` when this is such a start: a copy that is
 * running only gets a knock on the door, and a command in a terminal says nothing about the app.
 *
 * The program that starts it has made a mutex with its name, so until that one ends it may still come up. The mutex of every
 * running Skryb doesn't tell: it can be the version before, which was started in its place. */
static int never_came_up(const wchar_t *newest, int starts)
{
    wchar_t coming_up[LONGEST_REST] = L"Local\\Skryb-coming-up-";
    HANDLE mark;

    wcscat(coming_up, newest);
    if (exists(newest, L"\\tried"))
        return !is_made(coming_up) && !exists(newest, L"\\works");
    if (starts && !is_made(L"Local\\Skryb")) {
        CreateMutexW(NULL, FALSE, coming_up); /* before the mark is there, and until this program ends */
        mark = CreateFileW(in_folder(newest, L"\\tried"), GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
        if (mark != INVALID_HANDLE_VALUE)
            CloseHandle(mark);
    }
    return 0;
}

/* Its DLLs come from its own folder, not from this one, which may still hold those of 0.35. Windows doesn't put up a box
   about a damaged one, as the version before is started instead. */
static HMODULE load(const wchar_t *folder, const wchar_t *dll)
{
    DWORD before;
    BOOL quiet = SetThreadErrorMode(SEM_FAILCRITICALERRORS, &before);
    HMODULE loaded = LoadLibraryExW(in_folder(folder, dll), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (quiet)
        SetThreadErrorMode(before, NULL);
    return loaded;
}

/* What was typed after the program's own name, as it was typed. */
static const wchar_t *typed_arguments(void)
{
    const wchar_t *at = GetCommandLineW();
    int quoted = 0;

    while (*at != L'\0' && (quoted || (*at != L' ' && *at != L'\t'))) {
        quoted ^= *at == L'"';
        at++;
    }
    return at;
}

static int run_everything_in_one(DWORD *ended)
{
    static const wchar_t as_a_module[] = L" -m skryb";
    const wchar_t *program = in_folder(EVERYTHING_IN_ONE, INTERPRETER);
    const wchar_t *arguments = typed_arguments();
    wchar_t *command = calloc(wcslen(program) + wcslen(arguments) + LONGEST_NAME, sizeof(wchar_t));
    STARTUPINFOW startup = {sizeof(startup)};
    PROCESS_INFORMATION child;

    if (command == NULL)
        return 0;
    wcscpy(command, L"\"");
    wcscat(command, program);
    wcscat(command, L"\"");
    wcscat(command, as_a_module);
    wcscat(command, arguments);
    if (!CreateProcessW(program, command, NULL, NULL, CONSOLE, 0, NULL, NULL, &startup, &child))
        return 0;
    if (CONSOLE) {
        SetConsoleCtrlHandler(NULL, TRUE); /* Ctrl+C is for the command, whose end this one waits for */
        WaitForSingleObject(child.hProcess, INFINITE);
        GetExitCodeProcess(child.hProcess, ended);
    }
    CloseHandle(child.hThread);
    CloseHandle(child.hProcess);
    return 1;
}

/* Whether `folder` could be run at all. Its exit code goes to `ended`. */
static int run(const wchar_t *folder, int argc, wchar_t **argv, LONGLONG started, DWORD *ended)
{
    HMODULE version;
    run_version run_it;

    if (folder[0] == L'\0')
        return 0;
    if (wcscmp(folder, EVERYTHING_IN_ONE) == 0)
        return run_everything_in_one(ended);
    version = load(folder, L"\\skryb_host.dll");
    run_it = version == NULL ? NULL : (run_version)GetProcAddress(version, "skryb_host_run");
    if (run_it == NULL)
        return 0;
    *ended = (DWORD)run_it(argc, argv, CONSOLE, started);
    return 1;
}

#ifndef SKRYB_CONSOLE
static int run_settings_window(int argc, wchar_t **argv)
{
    const wchar_t *folder = EVERYTHING_IN_ONE; /* 0.35 didn't say */
    HMODULE window;
    int (*show)(void);
    int at;

    for (at = 2; at + 1 < argc; at++)
        if (wcscmp(argv[at], FROM_FLAG) == 0 && wcslen(argv[at + 1]) < LONGEST_NAME)
            folder = argv[at + 1];
    window = load(folder, SETTINGS_WINDOW_DLL);
    show = window == NULL ? NULL : (int (*)(void))GetProcAddress(window, "skryb_ui_run");
    return show == NULL ? 1 : show();
}
#endif

static int start(int argc, wchar_t **argv)
{
    wchar_t names[2][LONGEST_NAME];
    int plain = !CONSOLE && (argc == 1 || (argc == 2 && wcscmp(argv[1], L"--restart") == 0));
    LARGE_INTEGER started;
    DWORD ended = 1;
    int before_it;

    QueryPerformanceCounter(&started);
    if (!find_app())
        return 1;
#ifndef SKRYB_CONSOLE
    if (argc > 1 && wcscmp(argv[1], SETTINGS_WINDOW_FLAG) == 0)
        return run_settings_window(argc, argv);
#endif
    read_starts(names);
    before_it = names[1][0] != L'\0' && never_came_up(names[0], plain);
    if (run(names[before_it], argc, argv, started.QuadPart, &ended) || run(names[!before_it], argc, argv, started.QuadPart, &ended))
        return (int)ended;
#ifndef SKRYB_CONSOLE
    MessageBoxW(NULL, L"Some of Skryb's files are missing, so it can't start. Install Skryb again. Your settings and models stay.",
                L"Skryb", MB_ICONERROR | MB_SETFOREGROUND);
#endif
    return 1;
}

#ifdef SKRYB_CONSOLE
int wmain(int argc, wchar_t **argv)
{
    return start(argc, argv);
}
#else
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, LPWSTR command_line, int show)
{
    (void)instance;
    (void)previous;
    (void)command_line;
    (void)show;
    return start(__argc, __wargv);
}
#endif
