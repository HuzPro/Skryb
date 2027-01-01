; Inno Setup script for Skryb.
;
; scripts/build_installer.ps1 compiles it with these /D defines:
;   AppVersion  - the release version (display, tag, Add/Remove Programs)
;   PayloadDir  - what it ships: one whole version of Skryb (version\), and the
;                 `skryb` command (bin\)
;   NeededMB    - the room that takes on the disk
;
; Setup brings all of Skryb and downloads nothing. It unpacks the new version
; into a folder of its own, {app}\<version>, and changes no file of a Skryb
; that is already there. When the new one has shown that it can run, it takes
; over. crates/update/src/installed_versions.rs does that, and says why a
; Skryb that starts is left whenever the PC goes off. A command on the user's
; PATH makes `skryb` runnable from any terminal.
;
; It installs per user, so neither a first install nor an in-app update
; asks for admin rights. An in-app update runs this very silently with
; /WAITPID=<pid>. Since 0.36 Skryb adds /KEEPSRUNNING: it stays open while
; setup unpacks, and closes once setup writes that it is ready. Before, it
; closed first. Setup then starts the new version, or the old one if it had
; to stop. With /PROGRESSFILE=<path> it writes each step there as JSON, for
; Skryb and for the Settings window, which shows it in place of setup's own.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef PayloadDir
  #define PayloadDir "..\build\installer-payload"
#endif
#ifndef NeededMB
  #define NeededMB "150"
#endif
#ifndef Compression
  #define Compression "lzma2/max"
#endif
#ifndef SolidCompression
  #define SolidCompression "yes"
#endif

#define AppName "Skryb"
; What setups up to 0.35 left in {app}, and what is in the Python they brought:
; LEFT_BY_SETUPS_UP_TO_035 and PYTHON_UP_TO_035 in installed_versions.rs.
#define LeftUpTo035 "wheels\is-*.tmp,requirements\is-*.tmp,tools\release\is-*.tmp,python\Scripts\*.exe,python\Scripts\.empty,python\Scripts,wheels\skryb-*.whl,wheels,requirements\requirements-amd.txt,requirements\requirements-cpu.txt,requirements\requirements-nvidia.txt,requirements\requirements-all.txt,requirements\requirements.txt,requirements,installed.ini,LICENSE.txt,NOTICE.txt,THIRD-PARTY-NOTICES.txt,tools\release\__pycache__\*.cpython-312.pyc,tools\release\__pycache__,tools\release\__init__.py,tools\release\startup_file.py,tools\release\notices.py,tools\release,tools"
#define PythonUpTo035 "python\DLLs,python\Lib,python\include,python\libs,python\share,python\tcl,python\LICENSE.txt,python\python.exe,python\python.pdb,python\python3.dll,python\python3.pdb,python\python312.dll,python\python312.pdb,python\python312.zip,python\pythonw.exe,python\pythonw.pdb,python\vcruntime140.dll,python\vcruntime140_1.dll"

[Setup]
AppId={{9187E2EA-14AD-4006-88AB-4E230B8FF89C}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; No question about a folder that is there already: either the Skryb in it is updated, or Skryb gets
; one of its own in it (KeepToItsOwnFolder). The last page before setup begins says where it goes.
DirExistsWarning=no
AlwaysShowDirOnReadyPage=yes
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
; Every version brings its own list of what to remove, and [UninstallDelete] takes the rest.
UninstallLogMode=overwrite
Compression={#Compression}
SolidCompression={#SolidCompression}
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

[Files]
; These two come first, because a folder is known for Skryb's by them, and setup can be ended right
; after. Skryb repaints the icon in the colour chosen in Settings.
Source: "..\brand\skryb.ico"; DestDir: "{app}"; Flags: onlyifdoesntexist
Source: "{#PayloadDir}\version\skryb_host.dll"; DestDir: "{code:VersionFolder}"; Flags: ignoreversion uninsneveruninstall
Source: "{#PayloadDir}\version\*"; Excludes: "\skryb_host.dll"; DestDir: "{code:VersionFolder}"; Flags: recursesubdirs createallsubdirs ignoreversion uninsneveruninstall
Source: "{#PayloadDir}\bin\skryb.cmd"; DestDir: "{app}\bin"

[Icons]
; Skryb.exe runs whichever version is in use (native/host/skryb.c), and no update moves it. Before the
; first shortcut to it is made, the new version takes over (SkrybExe). IconFilename is {app}\skryb.ico,
; the file Skryb repaints in the colour chosen in Settings.
Name: "{group}\{#AppName}"; Filename: "{code:SkrybExe|{group}\{#AppName}.lnk}"; WorkingDir: "{app}"; IconFilename: "{app}\skryb.ico"; Flags: createonlyiffileexists
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{code:SkrybExe|{autodesktop}\{#AppName}.lnk}"; WorkingDir: "{app}"; IconFilename: "{app}\skryb.ico"; Flags: createonlyiffileexists; Tasks: desktopicon

[Run]
; No skipifsilent: after a silent in-app update this is what reopens Skryb.
Filename: "{app}\python\{#AppName}.exe"; WorkingDir: "{app}"; Description: "Start {#AppName}"; Flags: nowait postinstall

[UninstallDelete]
; An update leaves the shortcuts as they are, so they aren't in its list either.
Type: files; Name: "{autodesktop}\{#AppName}.lnk"
Type: files; Name: "{group}\{#AppName}.lnk"
Type: dirifempty; Name: "{group}"
; Never all of {app}: up to 0.35 setup took any folder that was typed, so somebody may keep other things in this one.
; DeleteSkryb takes the versions, what is left of 0.35 and what a setup left that was ended.
Type: files; Name: "{app}\starts.txt"
Type: files; Name: "{app}\starts.txt.tmp"
Type: files; Name: "{app}\skryb.ico"
Type: files; Name: "{app}\skryb.ico.tmp"
Type: dirifempty; Name: "{app}\bin"
Type: dirifempty; Name: "{app}"
; What `skryb --create-shortcut` and `skryb --enable-autostart` make.
Type: files; Name: "{userprograms}\{#AppName}.lnk"
Type: files; Name: "{userstartup}\{#AppName}.lnk"
; What WebView2 keeps for the window. It means nothing to a later install, unlike the settings, the History and the models.
Type: filesandordirs; Name: "{localappdata}\com.skryb.ui"

[Code]
const
  EnvironmentKey = 'Environment';
  ERROR_ALREADY_EXISTS = 183;
  SYNCHRONIZE = $00100000;
  WAIT_TIMEOUT = $102;
  WaitForExitMilliseconds = 60000;
  LookForHeldFilesTimes = 200;
  BetweenLooksMilliseconds = 50;
  WriteTimes = 100;
  BetweenWritesMilliseconds = 20;
  RM_SESSION_KEY_LENGTH = 32;
  RM_FORCE_SHUTDOWN = 1;

var
  ProgressFile: String;
  ShownPercent: Integer;
  Turn: THandle;             { held while this Setup is the one at work }
  VersionDir: String;        { where it unpacks the new version }
  FirstInstall: Boolean;     { there was no Skryb in the folder }
  UpdatingCopy: THandle;     { the Skryb that started this Setup }
  TakenOver: Boolean;        { every start runs the new version from now on }
  InstallFinished: Boolean;
  HeldFile: String;          { the file another program had open, when that stopped Setup }
  LacksRoom: Boolean;        { or the disk was too full }
  NotItsTurn: Boolean;       { or another Setup was at work }

function DriveLetter(): String;
begin
  Result := Copy(ExpandConstant('{app}'), 1, 1);
end;

{ --- progress for the Settings window ----------------------------------- }

{ One small JSON object, rewritten at each step. The reader ignores a file
  it catches half written and keeps showing the step before. While somebody
  reads it Setup can't write, so every step is tried again but a percent,
  which the next one makes up for. In UTF-8, which SaveStringToFile isn't:
  the path of the log has the user's name in it. }
function WriteProgress(const Step: String; Percent: Integer; const Extra: String): Boolean;
var
  Left: Integer;
  Lines: TArrayOfString;
begin
  Left := 1;
  if Step <> 'copying' then
    Left := WriteTimes;
  SetArrayLength(Lines, 1);
  Lines[0] := '{"step":"' + Step + '","percent":' + IntToStr(Percent) + ',"version":"{#AppVersion}"' + Extra + '}';
  repeat
    Result := (ProgressFile = '') or SaveStringsToUTF8FileWithoutBOM(ProgressFile, Lines, False);
    Left := Left - 1;
    if not Result and (Left > 0) then
      Sleep(BetweenWritesMilliseconds);
  until Result or (Left = 0);
end;

procedure WriteFailure();
var
  Log, Why: String;
begin
  Log := ExpandConstant('{log}');
  StringChangeEx(Log, '\', '\\', True);
  if HeldFile <> '' then
    Why := ',"held":"' + ExtractFileName(HeldFile) + '"'
  else if LacksRoom then
    Why := ',"room":{#NeededMB},"drive":"' + DriveLetter() + '"'
  else if NotItsTurn then
    Why := ',"another":true';
  WriteProgress('failed', 0, ',"log":"' + Log + '"' + Why);
end;

procedure CurInstallProgressChanged(CurProgress, MaxProgress: Integer);
var
  Percent: Integer;
begin
  if (MaxProgress <= 0) or TakenOver then
    Exit;
  Percent := Trunc(CurProgress * 100.0 / MaxProgress);
  if Percent = ShownPercent then
    Exit;
  ShownPercent := Percent;
  WriteProgress('copying', Percent, '');
end;

{ --- a folder of its own -------------------------------------------------- }

function HoldsAnything(const Folder: String): Boolean;
var
  Found: TFindRec;
begin
  Result := False;
  if not FindFirst(AddBackslash(Folder) + '*', Found) then
    Exit;
  try
    repeat
      Result := (Found.Name <> '.') and (Found.Name <> '..');
    until Result or not FindNext(Found);
  finally
    FindClose(Found);
  end;
end;

{ One that works, that somebody moved here by hand, or that a setup left when it
  was ended halfway. Up to 0.35 the icon came late, and up to 0.2 there was
  none. A folder called "python" is no sign: it can be somebody's own. }
function SkrybIsIn(const Folder: String): Boolean;
begin
  Result := FileExists(AddBackslash(Folder) + 'skryb.ico')
    or FileExists(AddBackslash(Folder) + 'python\{#AppName}.exe')
    or DirExists(AddBackslash(Folder) + 'python\Lib\site-packages\skryb');
end;

{ Whoever types D:\Programs, or gives it with /DIR=, has other things in there.
  Only "Browse" adds "\Skryb" by itself. }
procedure KeepToItsOwnFolder();
var
  Folder: String;
begin
  Folder := WizardDirValue();
  while HoldsAnything(Folder) and not SkrybIsIn(Folder) do
    Folder := AddBackslash(Folder) + '{#AppName}';
  WizardForm.DirEdit.Text := Folder;
end;

{ For the folder from the command line or of the last install, which can come
  without the page that asks for one. }
procedure InitializeWizard();
begin
  KeepToItsOwnFolder();
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  if CurPageID = wpSelectDir then
    KeepToItsOwnFolder();
  Result := True;
end;

{ --- one Setup at a time ------------------------------------------------- }

function NewMutex(Attributes: THandle; Owned: BOOL; Name: String): THandle;
  external 'CreateMutexW@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): BOOL;
  external 'CloseHandle@kernel32.dll stdcall';

{ Two would write the same files, and one run by hand would close the Skryb
  whose meeting an update waits for. Not Inno Setup's own SetupMutex: it ends
  Setup before that could say why or open the Skryb it was started by again.
  Someone who went back a page still has the turn. Windows takes it back when
  Setup ends, however that happens. }
function IsItsTurn(): Boolean;
begin
  if Turn = 0 then
  begin
    Turn := NewMutex(0, False, 'Local\{#AppName}-Setup');
    if DLLGetLastError() = ERROR_ALREADY_EXISTS then
    begin
      CloseHandle(Turn);
      Turn := 0;
    end;
  end;
  Result := Turn <> 0;
end;

function WhoseTurnItIs(const ThenDo: String): String;
begin
  Result := 'Another {#AppName} setup is running. It may be an update that waits for your meeting to end. '
    + ThenDo + ' once it is done.';
end;

{ --- the folder of the new version --------------------------------------- }

{ Always a new one. A Skryb of the same version may be running from the
  folder with its plain name, or a Setup that was ended left half of one. It
  is made at once, so another Setup at work in the same minute gets the next.
  Someone who went back a page comes here again. }
procedure ChooseVersionFolder();
var
  Another: Integer;
begin
  if VersionDir <> '' then
    RemoveDir(VersionDir);
  ForceDirectories(ExpandConstant('{app}'));
  VersionDir := ExpandConstant('{app}\{#AppVersion}');
  Another := 2;
  while not CreateDir(VersionDir) and DirExists(VersionDir) do
  begin
    VersionDir := ExpandConstant('{app}\{#AppVersion}.') + IntToStr(Another);
    Another := Another + 1;
  end;
end;

function VersionFolder(Param: String): String;
begin
  Result := VersionDir;
end;

{ The new version does what is left itself. }
function NewVersionCan(const Step: String): Boolean;
var
  ResultCode: Integer;
begin
  Result := Exec(VersionDir + '\skryb-check.exe', Step, VersionDir, SW_HIDE, ewWaitUntilTerminated, ResultCode)
    and (ResultCode = 0);
  Log(Format('%s: %d', [Step, ResultCode]));
end;

{ --- a Skryb that is running ------------------------------------------- }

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

{ Windows replaces and deletes no program that is running. An update only has
  to replace Skryb.exe, which the window runs too. pythonw.exe is a Skryb from
  before 0.36 that an update went back to, or one from before 0.19. An agent's
  skryb-cli.exe goes on with the version it was started from, but uninstalling
  has to close it as well. }
function FirstHeldFile(): String;
begin
  if IsUninstaller() then
    Result := FirstHeldFileOf(ExpandConstant('{app}\python\*.exe*'))
  else
  begin
    Result := FirstHeldFileOf(ExpandConstant('{app}\python\{#AppName}.exe'));
    if Result = '' then
      Result := FirstHeldFileOf(ExpandConstant('{app}\python\pythonw.exe'));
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

{ By force: Skryb mostly has no window open, and Windows closes a program
  without one in no other way. }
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

function CloseSkryb(): Boolean;
begin
  Result := WaitForHeldFiles();
  while not Result do
  begin
    Log('Another program is using ' + HeldFile);
    if SuppressibleMsgBox('Another program is using ' + ExtractFileName(HeldFile) + ' in Skryb''s folder.'
        + ' Close that program, then click Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
      Exit;
    Result := WaitForHeldFiles();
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
  HasShellFolder: Boolean;
begin
  if not FindFirst(AddBackslash(Folder) + '*', Found) then
    Exit;
  HasShellFolder := False;
  try
    repeat
      if Found.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0 then
      begin
        { Not through a link to another folder, which could lead anywhere. }
        if Deep and (Found.Name <> '.') and (Found.Name <> '..')
           and (Found.Attributes and FILE_ATTRIBUTE_REPARSE_POINT = 0) then
          PointShortcutsIn(Shell, AddBackslash(Folder) + Found.Name, True);
      end
      else if CompareText(ExtractFileExt(Found.Name), '.lnk') = 0 then
      begin
        if not HasShellFolder then
        begin
          ShellFolder := Shell.NameSpace(Folder);
          HasShellFolder := True;
        end;
        PointShortcutAtSkryb(ShellFolder, Folder, Found.Name);
      end;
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

function UpdatingCopyPid(): Integer;
begin
  Result := StrToIntDef(ExpandConstant('{param:WaitPid|0}'), 0);
end;

{ It closes its own window as well. }
function UpdatingCopyKeepsRunning(): Boolean;
begin
  Result := WasStartedWith('/KEEPSRUNNING');
end;

{ That one closes once it has read that the new version is ready, nobody is
  dictating and no meeting is recorded, however long it takes. One that closed
  first is stuck after a minute. }
procedure WaitForUpdatingCopy();
var
  Told: Boolean;
begin
  if UpdatingCopy = 0 then
    Exit;
  Told := False;
  if UpdatingCopyKeepsRunning() then
    repeat
      if not Told then
        Told := WriteProgress('ready', 100, '');
    until WaitForSingleObject(UpdatingCopy, BetweenLooksMilliseconds) <> WAIT_TIMEOUT
  else
    WaitForSingleObject(UpdatingCopy, WaitForExitMilliseconds);
end;

{ Up to 0.35 the settings window stayed open through an update to show the
  progress. It saves where it was and closes itself once it reads the
  "starting" or "failed" step; the Skryb started next reopens it there. A
  window that doesn't (one from before this handover existed) would keep
  showing the old version, so after three seconds it is closed, unless it says
  that the update failed. Up to 0.18 the window was its own skryb-ui.exe;
  since then it is a Skryb.exe started with "--settings-window". }
procedure WaitForOldSettingsWindows(ThenClose: Boolean);
var
  AppDir, Command: String;
  ResultCode: Integer;
begin
  { On a fresh install no prior Skryb exists in the install folder. Windows holds
    an exclusive image lock on python\Skryb.exe while any
    Skryb.exe --settings-window runs, so when it can be replaced and no
    pre-0.19 skryb-ui.exe is present, no old settings window can be running. }
  if FirstInstall or (CanBeReplaced(ExpandConstant('{app}\python\{#AppName}.exe'))
      and not FileExists(ExpandConstant('{app}\skryb-ui.exe'))
      and not FileExists(ExpandConstant('{app}\python\skryb-ui.exe'))) then
    Exit;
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
  if UpdatingCopyPid() > 0 then
    UpdatingCopy := OpenProcess(SYNCHRONIZE, False, UpdatingCopyPid());
  Result := True;
end;

function WhatItLacks(const ThenDo: String): String;
begin
  Result := '{#AppName} {#AppVersion} needs {#NeededMB} MB of room on drive ' + DriveLetter()
    + '. Make some room there, then ' + ThenDo + '.';
end;

{ Said before the first file, and not halfway through one. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Free, Total: Int64;
begin
  Result := '';
  NotItsTurn := not IsItsTurn();
  LacksRoom := not NotItsTurn and GetSpaceOnDisk64(DriveLetter() + ':\', Free, Total) and (Free < {#NeededMB} * 1000000);
  if NotItsTurn then
    Result := WhoseTurnItIs('Run this one again')
  else if LacksRoom then
    Result := WhatItLacks('run setup again')
  else
  begin
    FirstInstall := not DirExists(ExpandConstant('{app}\python'));
    ChooseVersionFolder();
  end;
end;

{ Setup run by hand asks before it closes Skryb. None of the files it copies is
  in use, so it wouldn't find out by itself that Skryb is open. }
procedure RegisterExtraCloseApplicationsResources();
begin
  if UpdatingCopyPid() > 0 then
    Exit;
  RegisterExtraCloseApplicationsResource(False, ExpandConstant('{app}\python\{#AppName}.exe'));
  RegisterExtraCloseApplicationsResource(False, ExpandConstant('{app}\python\pythonw.exe'));
end;

{ Up to here Skryb can go on running: nothing it uses has changed. }
function HandOver(): Boolean;
begin
  Result := NewVersionCan('check');
  if not Result then
  begin
    SuppressibleMsgBox('Some of Skryb''s new files can''t be read, so nothing was changed.'
      + ' A virus scanner may be holding them back. Run setup again in a few minutes.', mbError, MB_OK, IDOK);
    Exit;
  end;
  WaitForUpdatingCopy();
  WriteProgress('starting', 100, '');
  if not UpdatingCopyKeepsRunning() then
    WaitForOldSettingsWindows(True);
  Result := CloseSkryb();
  if not Result then
    Exit;
  Result := NewVersionCan('take-over');
  if not Result then
  begin
    HeldFile := '{#AppName}.exe';
    SuppressibleMsgBox('Setup couldn''t replace {#AppName}.exe. Restart your PC, then run setup again.', mbError, MB_OK, IDOK);
  end;
end;

{ What the shortcuts start. All files are there when Setup makes the first
  one, so it is the moment for the new version to take over. When it can't,
  Abort has Setup take back everything it did: a first install that failed
  leaves no shortcut and no entry in Windows' list of apps, and after an
  update that failed that list still names the version that is there.

  One that is there needs no other, and then this is no file, so Inno Setup
  leaves it alone. It would delete it first and make it anew, and take it away
  if a later step fails: whoever had Skryb before couldn't start it any more.
  Those of 0.18 are repaired in the end. }
function SkrybExe(Shortcut: String): String;
begin
  if not TakenOver then
  begin
    WizardForm.CancelButton.Enabled := False;
    WizardForm.StatusLabel.Caption := 'Checking that {#AppName} can start...';
    TakenOver := HandOver();
    if not TakenOver then
      Abort();
  end;
  if FileExists(Shortcut) and (CompareText(WizardForm.PrevAppDir, ExpandConstant('{app}')) = 0) then
    Result := ''
  else
    Result := ExpandConstant('{app}\python\{#AppName}.exe');
end;

{ [Run] starts the new version. An update that stopped after Skryb closed
  starts the version that is still there. }
procedure ReopenAfterStoppedUpdate();
var
  ResultCode: Integer;
begin
  if UpdatingCopyPid() <= 0 then
    Exit;
  if not UpdatingCopyKeepsRunning() then
    WaitForUpdatingCopy()
  else if (UpdatingCopy <> 0) and (WaitForSingleObject(UpdatingCopy, 0) <> 0) then
    Exit;
  try
    WaitForOldSettingsWindows(False);
    Exec(ExpandConstant('{app}\python\{#AppName}.exe'), '', ExpandConstant('{app}'), SW_SHOWNORMAL, ewNoWait, ResultCode);
  except
    Log('Skryb was not started again: ' + GetExceptionMessage);
  end;
end;

{ Setup ending any other way than a finished install, cancelled or failed,
  still says so, or Skryb and its window would wait forever. A first install
  leaves nothing. An update that failed after the new version took over leaves
  that one: it runs, and only the uninstaller and the number in Windows' list
  are still of the version before. }
procedure DeinitializeSetup();
begin
  if InstallFinished then
    Exit;
  WriteFailure();
  if (FirstInstall or not TakenOver) and (VersionDir <> '') then
  begin
    DelTree(VersionDir, True, True, True);
    if FirstInstall then
    begin
      DelTree(ExpandConstant('{app}\python'), True, True, True);
      DeleteFile(ExpandConstant('{app}\starts.txt'));
    end;
    RemoveDir(ExpandConstant('{app}'));  { unless there is something in it }
  end;
  ReopenAfterStoppedUpdate();
  { A Skryb up to 0.35 only knows that something went wrong, and where the log is. }
  if LacksRoom and (UpdatingCopyPid() > 0) and not UpdatingCopyKeepsRunning() then
    MsgBox(WhatItLacks('update again'), mbError, MB_OK);
end;

{ --- step hooks --------------------------------------------------------- }

procedure CurStepChanged(CurStep: TSetupStep);
begin
  { Setup run by hand closes Skryb before the first file is copied, as it said. }
  if (CurStep = ssInstall) and (UpdatingCopyPid() <= 0) and not CloseSkryb() then
    Abort();
  if CurStep = ssPostInstall then
  begin
    AddBinToPath();
    CloseHandle(Turn);  { the last page can stay open for hours }
  end;
  if CurStep = ssDone then
  begin
    InstallFinished := TakenOver;
    PointOldShortcutsAtSkryb();
  end;
end;

{ --- uninstalling -------------------------------------------------------- }

{ Names or patterns in Skryb's folder, with a comma between two. DelTree follows
  no link to another folder. RemoveDir would take one away even if there is
  something in that folder. }
procedure DeleteThese(const Names: String; AlsoWhatIsInThem: Boolean);
var
  List: TStringList;
  Index: Integer;
  Path: String;
begin
  List := TStringList.Create;
  try
    List.CommaText := Names;
    for Index := 0 to List.Count - 1 do
    begin
      Path := ExpandConstant('{app}\') + List[Index];
      DelTree(Path, False, True, AlsoWhatIsInThem);
      if DirExists(Path) and not HoldsAnything(Path) then
        RemoveDir(Path);
    end;
  finally
    List.Free;
  end;
end;

{ "0.36.0" or "0.36.0.2" with Skryb in it, and not another program's "20.1.0". }
function IsAVersion(const Name: String): Boolean;
var
  Index: Integer;
begin
  Result := (Name[1] <> '.') and FileExists(ExpandConstant('{app}\') + Name + '\skryb_host.dll');
  for Index := 1 to Length(Name) do
    if Pos(Name[Index], '0123456789.') = 0 then
      Result := False;
end;

{ By name, as tidy_up in crates/update/src/installed_versions.rs. }
procedure DeleteSkryb();
var
  App: String;
  Found: TFindRec;
begin
  App := ExpandConstant('{app}\');
  if FindFirst(App + '*', Found) then
  try
    repeat
      if IsAVersion(Found.Name) then
        DelTree(App + Found.Name, True, True, True)
      else if WildcardMatch(Found.Name, 'unins???.dat') and (Found.SizeLow = 0) then
      begin  { of a setup that was ended, and it knows of nothing to uninstall }
        DeleteFile(App + Found.Name);
        DeleteFile(App + ChangeFileExt(Found.Name, '.exe'));
      end;
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
  if DirExists(App + 'python\Lib\site-packages\skryb') then
    DeleteThese('{#PythonUpTo035}', True)
  else if not FileExists(App + 'python\python.exe') then  { it would be somebody's own Python }
    DeleteFile(App + 'python\python3.dll');
  if FileExists(App + 'tools\release\notices.py') then
    DeleteThese('{#LeftUpTo035}', False);
  DeleteThese('is-*.tmp,bin\is-*.tmp,python\is-*.tmp', False);
  DeleteThese('skryb-deleted-*,python\skryb-deleted-*,python\{#AppName}.exe*,python\skryb-cli.exe*', True);
  DeleteThese('python', False);
end;

function InitializeUninstall(): Boolean;
begin
  Result := IsItsTurn();
  if not Result then
    SuppressibleMsgBox(WhoseTurnItIs('Uninstall {#AppName}'), mbError, MB_OK, IDOK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    { Windows deletes no file of a running program, and Inno Setup's
      uninstaller doesn't close any. }
    WaitForHeldFiles();
    RemoveBinFromPath();
    DeleteSkryb();
  end;
end;
