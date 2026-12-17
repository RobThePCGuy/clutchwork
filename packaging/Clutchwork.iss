; Clutchwork installer: per person, no administrator needed. Built by tools/build_app.py.
#define AppVersion GetEnv("CLUTCHWORK_VERSION")
[Setup]
AppId={{6C1F4E2A-3B7D-4F0E-9E8A-7D5C2B1A9F10}
AppName=Clutchwork
AppVersion={#AppVersion}
AppPublisher=Clutchwork
DefaultDirName={localappdata}\Programs\Clutchwork
DefaultGroupName=Clutchwork
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=Clutchwork-Setup
Compression=lzma2/max
SolidCompression=yes
ChangesAssociations=yes
UninstallDisplayName=Clutchwork
WizardStyle=modern
LicenseFile=CREDITS.txt

[Files]
Source: "..\dist\Clutchwork\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\models\omr\*"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "CREDITS.txt"; DestDir: "{app}"; Flags: ignoreversion

[Tasks]
Name: "desktopicon"; Description: "Put Clutchwork on the desktop"

[Icons]
Name: "{userprograms}\Clutchwork"; Filename: "{app}\Clutchwork.exe"
Name: "{userdesktop}\Clutchwork"; Filename: "{app}\Clutchwork.exe"; Tasks: desktopicon
Name: "{userprograms}\Clutchwork credits"; Filename: "{app}\CREDITS.txt"

[Registry]
Root: HKCU; Subkey: "Software\Classes\Clutchwork.Model"; ValueType: string; ValueData: "LEGO model (Clutchwork)"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\Clutchwork.Model\shell\open\command"; ValueType: string; ValueData: """{app}\Clutchwork.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\.ldr\OpenWithProgids"; ValueType: string; ValueName: "Clutchwork.Model"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.mpd\OpenWithProgids"; ValueType: string; ValueName: "Clutchwork.Model"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.io\OpenWithProgids"; ValueType: string; ValueName: "Clutchwork.Model"; ValueData: ""; Flags: uninsdeletevalue
; where no other program claims these files, Clutchwork opens them on a double-click
Root: HKCU; Subkey: "Software\Classes\.ldr"; ValueType: string; ValueData: "Clutchwork.Model"; Flags: uninsdeletevalue createvalueifdoesntexist
Root: HKCU; Subkey: "Software\Classes\.mpd"; ValueType: string; ValueData: "Clutchwork.Model"; Flags: uninsdeletevalue createvalueifdoesntexist
Root: HKCU; Subkey: "Software\Classes\.io"; ValueType: string; ValueData: "Clutchwork.Model"; Flags: uninsdeletevalue createvalueifdoesntexist

[Run]
Filename: "{app}\Clutchwork.exe"; Description: "Open Clutchwork now"; Flags: nowait postinstall skipifsilent
