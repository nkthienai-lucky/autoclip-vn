using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Threading;
using System.Windows.Forms;

namespace AutoClipLauncher
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string port = "8765";
            if (args != null && args.Length > 0 && !string.IsNullOrWhiteSpace(args[0]))
            {
                port = args[0].Trim();
            }
            else
            {
                string envPort = Environment.GetEnvironmentVariable("AUTOCLIP_PORT");
                if (!string.IsNullOrWhiteSpace(envPort))
                {
                    port = envPort.Trim();
                }
            }

            string pyExe = FindPython(baseDir);
            if (pyExe == null)
            {
                MessageBox.Show(
                    "Khong tim thay runtime Python trong thu muc ung dung (runtime\\pythonw.exe hoac runtime\\python.exe).",
                    "AutoClip-VN",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            string url = string.Format("http://127.0.0.1:{0}", port);
            string healthUrl = url + "/api/health";

            if (IsHealthy(healthUrl))
            {
                OpenBrowser(url);
                return 0;
            }

            Environment.SetEnvironmentVariable("AUTOCLIP_HOME", baseDir);
            SetDefaultEnv("AUTOCLIP_DATA", Path.Combine(baseDir, "data"));
            SetDefaultEnv("AUTOCLIP_OUT", Path.Combine(baseDir, "out"));
            SetDefaultEnv("AUTOCLIP_WORK", Path.Combine(baseDir, "work"));
            Environment.SetEnvironmentVariable("PYTHONUTF8", "1");
            Environment.SetEnvironmentVariable("PYTHONIOENCODING", "utf-8");
            Environment.SetEnvironmentVariable("PYTHONNOUSERSITE", "1");

            string binDir = Path.Combine(baseDir, "bin");
            if (Directory.Exists(binDir))
            {
                string oldPath = Environment.GetEnvironmentVariable("PATH") ?? "";
                Environment.SetEnvironmentVariable("PATH", binDir + ";" + oldPath);
            }

            Process proc;
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = pyExe,
                    Arguments = string.Format("-m autoclip_vn.cli serve --host 127.0.0.1 --port {0}", port),
                    WorkingDirectory = baseDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                proc = Process.Start(psi);
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Khong khoi dong duoc AutoClip Studio: " + ex.Message,
                    "AutoClip-VN",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            if (proc == null)
            {
                MessageBox.Show(
                    "Khong khoi dong duoc tien trinh AutoClip Studio.",
                    "AutoClip-VN",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            DateTime deadline = DateTime.UtcNow.AddSeconds(60);
            while (DateTime.UtcNow < deadline)
            {
                if (proc.HasExited)
                {
                    MessageBox.Show(
                        string.Format("AutoClip Studio da dung som (ma loi {0}). Thu chay AutoClip-VN.bat de xem chi tiet.", proc.ExitCode),
                        "AutoClip-VN",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }
                if (IsHealthy(healthUrl))
                {
                    OpenBrowser(url);
                    return 0;
                }
                Thread.Sleep(500);
            }

            OpenBrowser(url);
            return 0;
        }

        private static string FindPython(string baseDir)
        {
            string[] candidates = new[]
            {
                Path.Combine(baseDir, "runtime", "pythonw.exe"),
                Path.Combine(baseDir, "runtime", "python.exe"),
                Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe"),
                Path.Combine(baseDir, ".venv", "Scripts", "python.exe")
            };
            foreach (string c in candidates)
            {
                if (File.Exists(c))
                {
                    return c;
                }
            }
            return null;
        }

        private static void SetDefaultEnv(string name, string fallback)
        {
            string cur = Environment.GetEnvironmentVariable(name);
            if (string.IsNullOrWhiteSpace(cur))
            {
                Environment.SetEnvironmentVariable(name, fallback);
            }
        }

        private static bool IsHealthy(string healthUrl)
        {
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(healthUrl);
                req.Method = "GET";
                req.Timeout = 1500;
                req.ReadWriteTimeout = 1500;
                using (var resp = (HttpWebResponse)req.GetResponse())
                {
                    return (int)resp.StatusCode == 200;
                }
            }
            catch
            {
                return false;
            }
        }

        private static void OpenBrowser(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch
            {
            }
        }
    }
}
