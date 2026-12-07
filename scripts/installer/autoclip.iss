#ifndef SourceDir
  #define SourceDir "..\..\dist\portable\AutoClip-VN-win-x64"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\portable"
#endif
#ifndef AppVersion
  #define AppVersion "0.3.1"
#endif

[Setup]
AppId={{8D6B2A1E-6F24-4B54-9F1E-4287A1D3B901}
AppName=AutoClip-VN
AppVersion={#AppVersion}
AppPublisher=nkthienai-lucky
AppPublisherURL=https://github.com/nkthienai-lucky/autoclip-vn
DefaultDirName={localappdata}\AutoClip-VN
DefaultGroupName=AutoClip-VN
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename=AutoClip-VN-Setup-win-x64
UninstallDisplayIcon={app}\AutoClip-VN.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "lite"; Description: "Gon nhe (Khuyen dung — sub YouTube + Groq Free STT + Remote GPU)"
Name: "full"; Description: "Day du offline (Cai them tach giong ONNX + Whisper offline)"
Name: "custom"; Description: "Tuy chon thanh phan"; Flags: iscustom

[Components]
Name: "core"; Description: "AutoClip Studio + FFmpeg + YouTube/Telegram/Scheduler All-in-One"; Types: lite full custom; Flags: fixed
Name: "addon_onnx"; Description: "Them: Tach giong & Do not AI offline (ONNX CPU, ~140 MB)"; Types: full
Name: "addon_whisper"; Description: "Them: Nhan loi Whisper offline (faster-whisper, ~240 MB)"; Types: full
Name: "addon_modal"; Description: "Them: Modal Serverless GPU SDK (~25 MB)"; Types: custom

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\AutoClip Studio"; Filename: "{app}\AutoClip-VN.exe"
Name: "{group}\Go cai dat AutoClip-VN"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AutoClip Studio"; Filename: "{app}\AutoClip-VN.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\python.exe"; Parameters: "-m autoclip_vn.studio.addons install local-onnx"; WorkingDir: "{app}"; Components: addon_onnx; StatusMsg: "Dang tai & cai dat ONNX CPU AI offline (~140 MB)..."; Flags: runhidden
Filename: "{app}\runtime\python.exe"; Parameters: "-m autoclip_vn.studio.addons install local-whisper"; WorkingDir: "{app}"; Components: addon_whisper; StatusMsg: "Dang cai dat Whisper offline (~240 MB)..."; Flags: runhidden
Filename: "{app}\runtime\python.exe"; Parameters: "-m autoclip_vn.studio.addons install modal"; WorkingDir: "{app}"; Components: addon_modal; StatusMsg: "Dang cai dat Modal Serverless GPU SDK (~25 MB)..."; Flags: runhidden
Filename: "{app}\AutoClip-VN.exe"; Description: "Mo AutoClip Studio ngay bay gio"; Flags: nowait postinstall skipifsilent
