; Inno Setup script for Skryb.
;
; Compiled by release/installer.py via ISCC with these /D defines:
;   AppVersion  - the release version (display, tag, Add/Remove Programs)
;   PayloadDir  - staged payload (standalone python, wheel, requirements, tools)
;   WheelFile   - the app wheel filename inside PayloadDir\wheels
;   ReqCpu/ReqCuda/ReqRocm - the three requirements filenames
;   PythonDigest/PackagesDigest - what the bundled Python and the requirements
;                 files contain, so an update can tell whether they changed
;
; The installer bundles a standalone CPython runtime and the app wheel but
; NOT PyTorch. At setup it detects the GPU, lets the user pick a runtime
; (NVIDIA / AMD / CPU), then pip-installs the matching requirements plus the
; app into the bundled Python. A launcher on the user's PATH makes
; `skryb` runnable from any terminal.
;
; It installs per user, so neither a first install nor an in-app update
; asks for admin rights. An in-app update runs this very silently with
; /WAITPID=<pid>: setup waits for that Skryb to exit, installs over it
; with the runtime chosen last time, and starts Skryb again. It leaves out
; the bundled Python and the packages while they are still the same. If it
; has to stop, it starts the Skryb it closed. With /PROGRESSFILE=<path> it
; writes each step there as JSON, for the Settings window to show in place of
; setup's own window.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef PayloadDir
  #define PayloadDir "..\build\installer-payload"
#endif
#ifndef WheelFile
  #define WheelFile "skryb-0.0.0-py3-none-any.whl"
#endif
#ifndef ReqCpu
  #define ReqCpu "requirements-cpu.txt"
#endif
#ifndef ReqCuda
  #define ReqCuda "requirements-nvidia.txt"
#endif
#ifndef ReqRocm
  #define ReqRocm "requirements-amd.txt"
#endif
#ifndef PythonDigest
  #define PythonDigest ""
#endif
#ifndef PackagesDigest
  #define PackagesDigest ""
#endif

#define AppName "Skryb"
#define CliName "skryb"

[Setup]
AppId={{9187E2EA-14AD-4006-88AB-4E230B8FF89C}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
PrivilegesRequired=lowest
; Setup turns on Windows' RedirectionGuard for itself, and the Skryb it starts after an update
; inherits it. The guard refuses any folder link made without admin rights (error 448), so a
; models folder the user moved to another drive by junction could not be read until Skryb was
; started again by hand. Setup installs for one user and never elevates, so the guard has
; nothing here to protect.
RedirectionGuard=no
RestartApplications=no
ChangesEnvironment=yes
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
; The 64-bit compressor in its own process: the same output, about a fifth faster to build.
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
WizardStyle=modern
SetupIconFile=..\brand\skryb.ico
UninstallDisplayName={#AppName} {#AppVersion}
UninstallDisplayIcon={app}\skryb.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Put Skryb on the desktop"; GroupDescription: "Shortcuts:"; Flags: unchecked

[InstallDelete]
; Up to 0.30 every update left its wheel behind, and pip left what it couldn't delete at the time.
Type: files; Name: "{app}\wheels\*.whl"
Type: filesandordirs; Name: "{app}\python\Lib\site-packages\~*"
; Made from the version that goes; WriteStartupFile makes it again.
Type: files; Name: "{app}\python\Lib\site-packages\skryb\modules.bin"

[Files]
; Skryb's own files first: an update that keeps the bundled Python never has to unpack it.
Source: "{#PayloadDir}\wheels\*"; DestDir: "{app}\wheels"; Flags: recursesubdirs deleteafterinstall
Source: "{#PayloadDir}\python\{#AppName}.exe"; DestDir: "{app}\python"; Flags: ignoreversion
Source: "{#PayloadDir}\python\{#CliName}-cli.exe"; DestDir: "{app}\python"; Flags: ignoreversion
Source: "{#PayloadDir}\requirements\*"; DestDir: "{app}\requirements"; Flags: recursesubdirs
Source: "{#PayloadDir}\tools\*"; DestDir: "{app}\tools"; Flags: recursesubdirs createallsubdirs
Source: "{#PayloadDir}\bin\skryb.cmd"; DestDir: "{app}\bin"
Source: "{#PayloadDir}\LICENSE.txt"; DestDir: "{app}"
Source: "{#PayloadDir}\NOTICE.txt"; DestDir: "{app}"
Source: "..\brand\skryb.ico"; DestDir: "{app}"
Source: "{#PayloadDir}\python\*"; Excludes: "\{#AppName}.exe,\{#CliName}-cli.exe"; DestDir: "{app}\python"; Flags: recursesubdirs createallsubdirs ignoreversion; Check: CopiesPython

[Icons]
; Skryb.exe is Skryb's own program beside the bundled Python (release/app_exe.py), so Windows
; lists the app as "Skryb"; started through pythonw.exe it was listed as "Python". IconFilename
; stays on {app}\skryb.ico, the file Skryb repaints in the colour chosen in Settings.
Name: "{group}\{#AppName}"; Filename: "{app}\python\{#AppName}.exe"; WorkingDir: "{app}"; IconFilename: "{app}\skryb.ico"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\{#AppName}.exe"; WorkingDir: "{app}"; IconFilename: "{app}\skryb.ico"; Tasks: desktopicon

[Run]
; No skipifsilent: after a silent in-app update this is what reopens Skryb.
Filename: "{app}\python\{#AppName}.exe"; WorkingDir: "{app}"; Description: "Start {#AppName}"; Flags: nowait postinstall

[UninstallDelete]
; pip writes into {app}\python at setup time; those files are not in the
; installer manifest, so force-remove the whole tree on uninstall.
Type: filesandordirs; Name: "{app}"
; What WebView2 keeps for the window. It means nothing to a later install, unlike the settings, the History and the models.
Type: filesandordirs; Name: "{localappdata}\com.skryb.ui"

[Code]
const
  EnvironmentKey = 'Environment';
  SYNCHRONIZE = $00100000;
  WaitForExitMilliseconds = 60000;
  LookForHeldFilesTimes = 20;
  BetweenLooksMilliseconds = 500;
  RM_SESSION_KEY_LENGTH = 32;
  RM_FORCE_SHUTDOWN = 1;

var
  TargetPage: TInputOptionWizardPage;
  DetectedTarget: Integer;   { 0 = CUDA, 1 = ROCm, 2 = CPU }
  DetectedGpuText: String;
  ProgressFile: String;
  ShownPercent: Integer;
  InstallFinished: Boolean;
  InstallFailed: Boolean;
  AppExeSetAside: String;    { Skryb.exe's path once it was renamed for the copy }
  KeepsPython: Boolean;      { this update leaves the bundled Python as it is }
  KeepsPackages: Boolean;    { and the packages installed in it }
  HeldFile: String;          { the file another program had open, when that stopped Setup }
  DownloadFailed: Boolean;   { or pip could not fetch the packages }

{ --- progress for the Settings window ----------------------------------- }

{ One small JSON object, rewritten at each step. The reader ignores a file
  it catches half written and keeps showing the step before. }
procedure WriteProgress(const Step: String; Percent: Integer; const Extra: String);
begin
  if ProgressFile = '' then
    Exit;
  SaveStringToFile(ProgressFile, '{"step":"' + Step + '","percent":' + IntToStr(Percent)
    + ',"version":"{#AppVersion}"' + Extra + '}', False);
end;

procedure WriteFailure();
var
  Log, Why: String;
begin
  InstallFailed := True;
  Log := ExpandConstant('{log}');
  StringChangeEx(Log, '\', '\\', True);
  if HeldFile <> '' then
    Why := ',"held":"' + ExtractFileName(HeldFile) + '"'
  else if DownloadFailed then
    Why := ',"download":true';
  WriteProgress('failed', 0, ',"log":"' + Log + '"' + Why);
end;

procedure CurInstallProgressChanged(CurProgress, MaxProgress: Integer);
var
  Percent: Integer;
begin
  if MaxProgress <= 0 then
    Exit;
  Percent := Trunc(CurProgress * 100.0 / MaxProgress);
  if Percent = ShownPercent then
    Exit;
  ShownPercent := Percent;
  WriteProgress('copying', Percent, '');
end;

{ --- hardware detection ------------------------------------------------- }

function ReadGpuNames(): String;
var
  TempFile: String;
  Command: String;
  ResultCode: Integer;
  Names: AnsiString;
begin
  Result := '';
  TempFile := ExpandConstant('{tmp}\gpu_names.txt');
  { Write the controller names as ASCII so LoadStringFromFile reads cleanly. }
  Command := '-NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_VideoController |'
    + ' ForEach-Object { $_.Name } | Out-File -FilePath ''' + TempFile + ''' -Encoding ascii"';
  if Exec('powershell.exe', Command, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
  begin
    if LoadStringFromFile(TempFile, Names) then
      Result := String(Names);
  end;
end;

function DetectTarget(): Integer;
var
  Names: String;
begin
  DetectedGpuText := Trim(ReadGpuNames());
  Names := Uppercase(DetectedGpuText);
  if Pos('NVIDIA', Names) > 0 then
    Result := 0
  else if (Pos('AMD', Names) > 0) or (Pos('RADEON', Names) > 0) then
    Result := 1
  else
    Result := 2;
end;

{ --- wizard ------------------------------------------------------------- }

function PreviousTargetIndex(): Integer;
begin
  Result := StrToIntDef(GetPreviousData('Target', ''), -1);
  if (Result < 0) or (Result > 2) then
    Result := DetectedTarget;
end;

{ A /TARGET=cpu|cuda|rocm command-line switch overrides detection, which
  makes the installer scriptable for silent / unattended deployments. }
function ParamTargetIndex(): Integer;
var
  Value: String;
begin
  Value := Lowercase(ExpandConstant('{param:Target|}'));
  if Value = 'cuda' then
    Result := 0
  else if Value = 'rocm' then
    Result := 1
  else if Value = 'cpu' then
    Result := 2
  else
    Result := -1;
end;

function EffectiveTargetIndex(): Integer;
begin
  Result := ParamTargetIndex();
  if Result < 0 then
    Result := TargetPage.SelectedValueIndex;
end;

procedure InitializeWizard();
var
  Description: String;
begin
  DetectedTarget := DetectTarget();
  if DetectedGpuText = '' then
    DetectedGpuText := '(Windows didn''t name one)';

  Description :=
    'Graphics in this PC:' + #13#10#13#10
    + DetectedGpuText + #13#10#13#10
    + 'Setup has picked the best match. It downloads about 2 GB for a'
    + ' graphics card, or about 330 MB for the processor.';

  TargetPage := CreateInputOptionPage(wpSelectDir,
    'Where Skryb runs', 'Skryb turns speech into text on your own PC.',
    Description, True, False);
  TargetPage.Add('NVIDIA graphics card');
  TargetPage.Add('AMD graphics card (RX 7000 or newer)');
  TargetPage.Add('Processor or Intel NPU');
  if ParamTargetIndex() >= 0 then
    TargetPage.SelectedValueIndex := ParamTargetIndex()
  else
    TargetPage.SelectedValueIndex := PreviousTargetIndex();
end;

{ Reinstalls and in-app updates keep the runtime chosen last time. }
procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  SetPreviousData(PreviousDataKey, 'Target', IntToStr(EffectiveTargetIndex()));
end;

function ChosenRequirements(): String;
begin
  case EffectiveTargetIndex() of
    0: Result := '{#ReqCuda}';
    1: Result := '{#ReqRocm}';
  else
    Result := '{#ReqCpu}';
  end;
end;

{ --- what an update can leave as it is ---------------------------------- }

function UpdatingCopyPid(): Integer;
begin
  Result := StrToIntDef(ExpandConstant('{param:WaitPid|0}'), 0);
end;

{ Setup notes in this file what it has finished installing. }
function InstalledList(): String;
begin
  Result := ExpandConstant('{app}\installed.ini');
end;

{ An empty note means "not known": the part is being replaced, or that failed. }
procedure NoteInstalled(const Part, Contents: String);
begin
  SetIniString('Installed', Part, Contents, InstalledList());
end;

{ Only an in-app update leaves anything out. Setup run by hand installs every
  part again, to repair a damaged Skryb. }
function StillInstalled(const Part, Contents: String): Boolean;
begin
  Result := (UpdatingCopyPid() > 0) and (Contents <> '')
    and (GetIniString('Installed', Part, '', InstalledList()) = Contents);
end;

function ChosenPackages(): String;
begin
  if '{#PackagesDigest}' = '' then
    Result := ''
  else
    Result := ChosenRequirements() + ' {#PackagesDigest}';
end;

{ The bundled Python is some 3,400 files, which Windows scans again after each
  copy, and pip then reads every package: most of the time Skryb is closed for
  an update. Both change in few releases. }
procedure FindWhatToKeep();
begin
  KeepsPython := StillInstalled('Python', '{#PythonDigest}');
  KeepsPackages := KeepsPython and StillInstalled('Packages', ChosenPackages());
end;

{ Called once for every file of the bundled Python. }
function CopiesPython(): Boolean;
begin
  Result := not KeepsPython;
end;

{ --- files another program is using ------------------------------------- }

function CanBeReplaced(const FileName: String): Boolean;
var
  Stream: TFileStream;
begin
  Result := True;
  if not FileExists(FileName) then
    Exit;
  try
    Stream := TFileStream.Create(FileName, fmOpenReadWrite or fmShareExclusive);
    Stream.Free;
  except
    Result := False;
  end;
end;

function FirstHeldFileOf(const Pattern: String): String;
var
  Found: TFindRec;
  FileName: String;
begin
  Result := '';
  if not FindFirst(Pattern, Found) then
    Exit;
  try
    repeat
      FileName := ExtractFilePath(Pattern) + Found.Name;
      if (Found.Attributes and FILE_ATTRIBUTE_DIRECTORY = 0) and not CanBeReplaced(FileName) then
        Result := FileName;
    until (Result <> '') or not FindNext(Found);
  finally
    FindClose(Found);
  end;
end;

{ The programs and libraries Setup is about to copy over: Windows refuses that
  for one that is running. }
function FirstHeldFile(): String;
var
  Python: String;
begin
  Python := ExpandConstant('{app}\python\');
  if KeepsPython then
    Result := FirstHeldFileOf(Python + '{#CliName}-cli.exe')
  else
  begin
    Result := FirstHeldFileOf(Python + '*.exe');
    if Result = '' then
      Result := FirstHeldFileOf(Python + '*.dll');
    if Result = '' then
      Result := FirstHeldFileOf(Python + 'DLLs\*');
  end;
end;

function RmStartSession(var Session: DWORD; Flags: DWORD; SessionKey: String): DWORD;
  external 'RmStartSession@rstrtmgr.dll stdcall';
function RmRegisterResources(Session, FileCount: DWORD; var FileName: String;
  ProgramCount, Programs, ServiceCount, Services: DWORD): DWORD;
  external 'RmRegisterResources@rstrtmgr.dll stdcall';
function RmShutdown(Session, ActionFlags, StatusCallback: DWORD): DWORD;
  external 'RmShutdown@rstrtmgr.dll stdcall';
function RmEndSession(Session: DWORD): DWORD;
  external 'RmEndSession@rstrtmgr.dll stdcall';

function WasStartedWith(const Switch: String): Boolean;
var
  Index: Integer;
begin
  Result := False;
  for Index := 1 to ParamCount do
    if CompareText(ParamStr(Index), Switch) = 0 then
      Result := True;
end;

{ The answer on the page that lists the programs in the way. A silent Setup
  shows no page, and its answer is yes. Uninstalling has no such page: whoever
  confirmed it wants Skryb gone. }
function MayCloseWhatIsInTheWay(): Boolean;
begin
  if IsUninstaller() then
    Result := True
  else
    Result := WizardForm.PreparingYesRadio.Checked and not WasStartedWith('/NOCLOSEAPPLICATIONS');
end;

{ Setup asks Windows to close Skryb only after CurStepChanged(ssInstall), too
  late for the look at held files, so it is asked here for the same thing. By
  force: Skryb mostly has no window open, and Windows closes a program without
  one in no other way. }
procedure CloseProgramsUsing(FileName: String);
var
  Session, Failure: DWORD;
  SessionKey: String;
begin
  SetLength(SessionKey, RM_SESSION_KEY_LENGTH + 1);
  if RmStartSession(Session, 0, SessionKey) <> 0 then
    Exit;
  Failure := RmRegisterResources(Session, 1, FileName, 0, 0, 0, 0);
  if Failure = 0 then
    Failure := RmShutdown(Session, RM_FORCE_SHUTDOWN, 0);
  Log(Format('Asked Windows to close the programs using %s: %d', [FileName, Failure]));
  RmEndSession(Session);
end;

{ Some programs take a moment to close. }
function WaitForHeldFiles(): Boolean;
var
  Look: Integer;
  AskedToClose: String;
begin
  for Look := 1 to LookForHeldFilesTimes do
  begin
    HeldFile := FirstHeldFile();
    if HeldFile = '' then
      Break;
    if (HeldFile <> AskedToClose) and MayCloseWhatIsInTheWay() then
    begin
      AskedToClose := HeldFile;
      CloseProgramsUsing(HeldFile);
    end;
    Sleep(BetweenLooksMilliseconds);
  end;
  Result := HeldFile = '';
end;

{ Before the first file is copied, so a Setup that stops here leaves Skryb whole. }
procedure StopIfFilesAreHeld();
begin
  while not WaitForHeldFiles() do
  begin
    Log('Another program is using ' + HeldFile);
    if SuppressibleMsgBox('Another program is using ' + ExtractFileName(HeldFile) + ' in Skryb''s folder.'
        + ' Close that program, then click Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
      Abort();
  end;
end;

{ --- dependency installation ------------------------------------------- }

function RunPython(const Args, WorkingDir, StatusText, Step: String): Integer;
var
  ResultCode, ShowCmd: Integer;
begin
  WizardForm.StatusLabel.Caption := StatusText;
  WriteProgress(Step, 0, '');
  { A silent in-app update keeps pip's console out of the way. }
  if WizardSilent() then
    ShowCmd := SW_HIDE
  else
    ShowCmd := SW_SHOW;
  if not Exec(ExpandConstant('{app}\python\python.exe'), Args, WorkingDir,
             ShowCmd, ewWaitUntilTerminated, ResultCode) then
    Result := -1
  else
    Result := ResultCode;
end;

{ --isolated makes pip ignore the user's global pip.ini and PIP_* env vars
  (e.g. a constraints file pinning a ROCm torch), so the install is hermetic
  and not broken by the machine's ambient pip config. }
function PipInstall(const What, StatusText, Step: String): Boolean;
begin
  Result := RunPython('-m pip install --isolated --no-warn-script-location ' + What, '', StatusText, Step) = 0;
end;

function InstallPackages(): Boolean;
begin
  NoteInstalled('Packages', '');
  Result := PipInstall('-r "' + ExpandConstant('{app}\requirements\') + ChosenRequirements() + '"',
    'Downloading what Skryb needs to run on your PC. This can take several minutes...', 'runtime');
  DownloadFailed := not Result;
end;

{ pip leaves a wheel of the version it already has alone unless it is told to
  install it again, so running Setup twice would not mend a damaged Skryb. }
function InstallApp(): Boolean;
begin
  Result := PipInstall('--no-deps --force-reinstall "' + ExpandConstant('{app}\wheels\{#WheelFile}') + '"',
    'Installing Skryb...', 'app');
end;

{ Best effort: without this file, which the wheel can't bring, Skryb only starts
  more slowly. Isolated, so it finds the libraries that were just installed and
  not those of another Python on this PC. }
procedure WriteStartupFile();
begin
  RunPython('-I "' + ExpandConstant('{app}\tools\release\startup_file.py') + '"', '',
    'Making Skryb start faster...', 'app');
end;

{ Best effort: a failed notices pass must not fail the whole install. }
procedure WriteNotices();
begin
  RunPython('-m release.notices "' + ExpandConstant('{app}\THIRD-PARTY-NOTICES.txt') + '"',
    ExpandConstant('{app}\tools'), 'Writing down the licences...', 'notices');
end;

function InstallDependencies(): Boolean;
begin
  Result := (KeepsPackages or InstallPackages()) and InstallApp();
  if Result then
    WriteStartupFile();
  if Result and not KeepsPackages then
  begin
    WriteNotices();
    NoteInstalled('Packages', ChosenPackages());
  end;
end;

{ --- user PATH ---------------------------------------------------------- }

function PathContains(const Paths, Dir: String): Boolean;
begin
  Result := Pos(';' + Lowercase(Dir) + ';', ';' + Lowercase(Paths) + ';') > 0;
end;

procedure AddBinToPath();
var
  Paths, BinDir: String;
begin
  BinDir := ExpandConstant('{app}\bin');
  if not RegQueryStringValue(HKCU, EnvironmentKey, 'Path', Paths) then
    Paths := '';
  if PathContains(Paths, BinDir) then
    Exit;
  if (Paths <> '') and (Paths[Length(Paths)] <> ';') then
    Paths := Paths + ';';
  RegWriteExpandStringValue(HKCU, EnvironmentKey, 'Path', Paths + BinDir);
end;

procedure RemoveBinFromPath();
var
  Paths, BinDir: String;
  Marker: String;
begin
  BinDir := ExpandConstant('{app}\bin');
  if not RegQueryStringValue(HKCU, EnvironmentKey, 'Path', Paths) then
    Exit;
  Marker := ';' + Paths + ';';
  StringChangeEx(Marker, ';' + BinDir + ';', ';', True);
  { Trim the sentinel semicolons we added for the search. }
  if (Length(Marker) >= 2) and (Copy(Marker, 1, 1) = ';') then
    Delete(Marker, 1, 1);
  if (Length(Marker) >= 1) and (Copy(Marker, Length(Marker), 1) = ';') then
    Delete(Marker, Length(Marker), 1);
  RegWriteExpandStringValue(HKCU, EnvironmentKey, 'Path', Marker);
end;

{ --- shortcuts from earlier versions ------------------------------------- }

{ Up to 0.18 every shortcut started "pythonw.exe -m skryb". Setup rewrites the
  ones it made; a copy it doesn't own (pinned to the taskbar, dragged to the
  desktop, put in Startup) would go on starting Skryb as "Python". One that
  can't be read or changed is left alone: it still starts Skryb.

  Read through Explorer's own Shell.Application: WScript.Shell's
  CreateShortcut comes back empty for a path with a character outside the
  system code page (a check mark in the name, a user folder in another
  script). }
procedure PointShortcutAtSkryb(ShellFolder: Variant; const Folder, Name: String);
var
  Item, Link: Variant;
  Target, Arguments: String;
begin
  try
    Item := ShellFolder.ParseName(Name);
    Link := Item.GetLink;
    Target := Link.Path;
    Arguments := Link.Arguments;
    Arguments := Trim(Arguments);
    if (CompareText(Target, ExpandConstant('{app}\python\pythonw.exe')) = 0)
       and (Pos('-m skryb ', Arguments + ' ') = 1) then
    begin
      Link.Path := ExpandConstant('{app}\python\{#AppName}.exe');
      Link.Arguments := Trim(Copy(Arguments, Length('-m skryb') + 1, Length(Arguments)));
      Link.Save;
      Log('Pointed an older shortcut at {#AppName}.exe: ' + AddBackslash(Folder) + Name);
    end;
  except
    Log('Left a shortcut as it was: ' + AddBackslash(Folder) + Name + ' (' + GetExceptionMessage + ')');
  end;
end;

procedure PointShortcutsIn(Shell: Variant; const Folder: String; Deep: Boolean);
var
  Found: TFindRec;
  ShellFolder: Variant;
begin
  if not FindFirst(AddBackslash(Folder) + '*', Found) then
    Exit;
  try
    ShellFolder := Shell.NameSpace(Folder);
    repeat
      if Found.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0 then
      begin
        { Not through a link to another folder, which could lead anywhere. }
        if Deep and (Found.Name <> '.') and (Found.Name <> '..')
           and (Found.Attributes and FILE_ATTRIBUTE_REPARSE_POINT = 0) then
          PointShortcutsIn(Shell, AddBackslash(Folder) + Found.Name, True);
      end
      else if CompareText(ExtractFileExt(Found.Name), '.lnk') = 0 then
        PointShortcutAtSkryb(ShellFolder, Folder, Found.Name);
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
end;

{ The desktop itself, the Start menu (Startup is inside it) and where Windows
  keeps taskbar pins. }
procedure PointOldShortcutsAtSkryb();
var
  Shell: Variant;
begin
  try
    Shell := CreateOleObject('Shell.Application');
  except
    Log('Older shortcuts were not checked: ' + GetExceptionMessage);
    Exit;
  end;
  PointShortcutsIn(Shell, ExpandConstant('{userdesktop}'), False);
  PointShortcutsIn(Shell, ExpandConstant('{userprograms}'), True);
  PointShortcutsIn(Shell, ExpandConstant('{userappdata}\Microsoft\Internet Explorer\Quick Launch'), True);
end;

{ --- in-app update ------------------------------------------------------ }

function OpenProcess(DesiredAccess: DWORD; InheritHandle: BOOL; ProcessId: DWORD): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Milliseconds: DWORD): DWORD;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): BOOL;
  external 'CloseHandle@kernel32.dll stdcall';

{ Skryb starts this and quits; its files are locked until that process is
  gone. Past the minute, Restart Manager closes whatever is left. }
procedure WaitForUpdatingCopy();
var
  Pid: Integer;
  Process: THandle;
begin
  Pid := UpdatingCopyPid();
  if Pid <= 0 then
    Exit;
  Process := OpenProcess(SYNCHRONIZE, False, Pid);
  if Process = 0 then
    Exit;
  WaitForSingleObject(Process, WaitForExitMilliseconds);
  CloseHandle(Process);
end;

{ The Settings window is a second process of Skryb.exe ("--settings-window"),
  and through an in-app update it stays open to show the progress. Windows
  won't replace the file of a running program, but it will rename it: the
  window carries on from the renamed file while the new Skryb.exe is copied
  in. This runs before Setup looks for programs to close, so it finds
  nothing using Skryb.exe and leaves the window open. A Skryb that is still
  running is closed all the same, for the Python library it has loaded; the
  window doesn't load it. }
procedure SetRunningAppExeAside();
var
  Exe: String;
begin
  Exe := ExpandConstant('{app}\python\{#AppName}.exe');
  { Left by an install whose window was still open; gone unless it still is. }
  DeleteFile(Exe + '.old');
  if FileExists(Exe) and not FileExists(Exe + '.old') and RenameFile(Exe, Exe + '.old') then
    AppExeSetAside := Exe;
end;

{ Skryb.exe is back in place however Setup ends: an install that stopped
  before copying the new one gets the old one back, and after a finished
  one the old file goes, unless a window is still running from it. }
procedure SettleAppExeSetAside();
begin
  if AppExeSetAside = '' then
    Exit;
  if FileExists(AppExeSetAside) then
    DeleteFile(AppExeSetAside + '.old')
  else
    RenameFile(AppExeSetAside + '.old', AppExeSetAside);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  FindWhatToKeep();
  SetRunningAppExeAside();
  Result := '';
end;

{ An update that keeps the bundled Python copies no library, so Setup would
  leave a stuck Skryb running under the new files. }
procedure RegisterExtraCloseApplicationsResources();
begin
  RegisterExtraCloseApplicationsResource(False, ExpandConstant('{app}\python\python3.dll'));
end;

{ The old version's Settings window saves where it was and closes itself
  once it reads the "starting" or "failed" step; the Skryb started next
  reopens it there. A window that doesn't (one from before this handover
  existed) would keep showing the old version, so after three seconds it is
  closed, unless it says that the update failed. Up to 0.18 the window was its
  own skryb-ui.exe; since then it is a Skryb.exe started with
  "--settings-window". Windows goes on reporting that process under the name
  it was started by after its file is renamed. }
procedure WaitForOldSettingsWindows(ThenClose: Boolean);
var
  AppDir, Command: String;
  ResultCode: Integer;
begin
  AppDir := ExpandConstant('{app}') + '\';
  { PowerShell's single-quoted string doubles a quote inside it. }
  StringChangeEx(AppDir, #39, #39#39, True);
  Command := '-NoProfile -ExecutionPolicy Bypass -Command "$app = ' + #39 + AppDir + #39 + ';'
    + ' $old = @(Get-CimInstance Win32_Process | Where-Object { $line = [string]$_.CommandLine;'
    + ' $line.IndexOf($app, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and ($_.Name -eq ''skryb-ui.exe'''
    + ' -or ($_.Name -eq ''{#AppName}.exe'' -and $line.Contains('' --settings-window''))) }'
    + ' | ForEach-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue });'
    + ' $old | Wait-Process -Timeout 3 -ErrorAction SilentlyContinue;';
  if ThenClose then
    Command := Command
      + ' $old | Where-Object { -not $_.HasExited } | Stop-Process -Force -ErrorAction SilentlyContinue';
  Command := Command + '"';
  Exec('powershell.exe', Command, '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

function InitializeSetup(): Boolean;
begin
  ProgressFile := ExpandConstant('{param:ProgressFile|}');
  ShownPercent := -1;
  WriteProgress('closing', 0, '');
  WaitForUpdatingCopy();
  Result := True;
end;

{ [Run] starts the new version. An update that stopped before that closed
  Skryb for nothing, so the version that is still there is started again. }
procedure ReopenAfterStoppedUpdate();
var
  ResultCode: Integer;
begin
  if UpdatingCopyPid() <= 0 then
    Exit;
  try
    WaitForOldSettingsWindows(False);
    Exec(ExpandConstant('{app}\python\{#AppName}.exe'), '', ExpandConstant('{app}'), SW_SHOWNORMAL, ewNoWait, ResultCode);
  except
    Log('Skryb was not started again: ' + GetExceptionMessage);
  end;
end;

{ Setup ending any other way than a finished install, cancelled or failed,
  still tells the Settings window, which would otherwise wait forever. }
procedure DeinitializeSetup();
begin
  SettleAppExeSetAside();
  if InstallFinished then
    Exit;
  if not InstallFailed then
    WriteFailure();
  ReopenAfterStoppedUpdate();
end;

{ --- step hooks --------------------------------------------------------- }

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    StopIfFilesAreHeld();
    if CopiesPython() then
      NoteInstalled('Python', '');
  end;
  if CurStep = ssPostInstall then
  begin
    NoteInstalled('Python', '{#PythonDigest}');
    AddBinToPath();
    PointOldShortcutsAtSkryb();
    if not InstallDependencies() then
    begin
      WriteFailure();
      SuppressibleMsgBox('Setup couldn''t download everything Skryb needs. Check your'
        + ' internet connection and run setup again.' + #13#10#13#10
        + 'If that doesn''t help, this command shows what goes wrong:' + #13#10#13#10
        + ExpandConstant('{app}') + '\python\python.exe -m pip install -r '
        + ExpandConstant('{app}') + '\requirements\' + ChosenRequirements(),
        mbError, MB_OK, IDOK);
    end
    else
      WriteProgress('starting', 100, '');
    WaitForOldSettingsWindows(not InstallFailed);
  end;
  if CurStep = ssDone then
    InstallFinished := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    { Windows deletes no file of a running program, and Inno Setup's
      uninstaller doesn't close any. }
    WaitForHeldFiles();
    RemoveBinFromPath();
  end;
end;
