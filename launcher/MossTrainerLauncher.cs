using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("OpenMOSS MOSS-Image LoRA Trainer Launcher")]
[assembly: AssemblyDescription("Zero-console native Windows launcher for OpenMOSS MOSS-Image LoRA Trainer")]
[assembly: AssemblyProduct("OpenMOSS MOSS-Image LoRA Trainer")]
[assembly: AssemblyVersion("1.10.2.0")]
[assembly: AssemblyFileVersion("1.10.2.0")]

static class MossTrainerLauncher
{
    [STAThread]
    static void Main(string[] args)
    {
        try
        {
            string rootDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string guiScript = Path.Combine(rootDir, "gui_local.py");
            string installBat = Path.Combine(rootDir, "install_windows.bat");
            string installPs1 = Path.Combine(rootDir, "scripts", "install.ps1");

            if (!File.Exists(guiScript))
            {
                MessageBox.Show(
                    "未找到主程序脚本：\n" + guiScript + "\n\n请将 MOSS_LoRA_Trainer.exe 保持在项目根目录内（如需桌面启动请右键创建快捷方式）。",
                    "OpenMOSS MOSS-Image LoRA 训练器",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            // 1. 优先定位自带 Tkinter + PyTorch CUDA 的完整独立环境（如 ./venv 或完整便携环境）
            string guiPy = ResolveGuiPython(rootDir);
            if (!string.IsNullOrEmpty(guiPy))
            {
                LaunchGuiWithCheck(guiPy, guiScript, rootDir);
                return;
            }

            // 2. 纯净新机或仅含无 Tk 整合包：引导一键自动包内安装独立 Python + 匹配驱动环境
            DialogResult choice = MessageBox.Show(
                "未检测到带有图形界面库 (Tkinter) 的 Python 环境。\n" +
                "（注：ComfyUI portable 自带的 python_embeded 通常精简掉了 tkinter，仅用于后端训练，不能直接拉起图形界面。）\n\n" +
                "是否立即启动一键包内自动配置程序？\n" +
                "• 如检测到已有 ComfyUI 整合包，支持零重复复用；\n" +
                "• 如为纯净新电脑，将自动往包内拉取独立 Python 3.12 与匹配环境。",
                "OpenMOSS MOSS-Image LoRA 训练器",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question
            );
            if (choice == DialogResult.Yes)
            {
                if (File.Exists(installBat))
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = installBat,
                        WorkingDirectory = rootDir,
                        UseShellExecute = true
                    });
                }
                else if (File.Exists(installPs1))
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = "powershell.exe",
                        Arguments = "-NoProfile -ExecutionPolicy Bypass -File \"" + installPs1 + "\"",
                        WorkingDirectory = rootDir,
                        UseShellExecute = true
                    });
                }
            }
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "启动控制台时发生异常：\n" + ex.Message,
                "OpenMOSS MOSS-Image LoRA 训练器",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
    }

    static void LaunchGuiWithCheck(string pythonExe, string scriptPath, string rootDir)
    {
        string errLogPath = Path.Combine(rootDir, "workspace", "_launcher_last_error.txt");
        try
        {
            if (File.Exists(errLogPath)) File.Delete(errLogPath);
        }
        catch { }

        var psi = new ProcessStartInfo
        {
            FileName = pythonExe,
            Arguments = "\"" + scriptPath + "\"",
            WorkingDirectory = rootDir,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        string pyDir = Path.GetDirectoryName(pythonExe) ?? "";
        string scriptsDir = Path.Combine(pyDir, "Scripts");
        string existingPath = Environment.GetEnvironmentVariable("PATH") ?? "";
        psi.EnvironmentVariables["PATH"] = scriptsDir + ";" + pyDir + ";" + existingPath;
        psi.EnvironmentVariables["MOSS_STARTUP_ERROR_LOG"] = errLogPath;

        Process proc = Process.Start(psi);
        if (proc != null && proc.WaitForExit(1400))
        {
            if (proc.ExitCode != 0)
            {
                string detail = "";
                try
                {
                    if (File.Exists(errLogPath)) detail = File.ReadAllText(errLogPath, System.Text.Encoding.UTF8);
                }
                catch { }
                MessageBox.Show(
                    "图形控制台启动失败（退出码 " + proc.ExitCode + "）。\n" +
                    "所用解释器：" + pythonExe + "\n\n" +
                    (string.IsNullOrWhiteSpace(detail) ? "请尝试双击 install_windows.bat 修复包内环境。" : detail),
                    "OpenMOSS MOSS-Image LoRA 训练器",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
            }
        }
    }

    static string PreferPythonw(string pyPath)
    {
        if (string.IsNullOrWhiteSpace(pyPath)) return null;
        try
        {
            if (!File.Exists(pyPath)) return null;
            string dir = Path.GetDirectoryName(pyPath);
            if (!string.IsNullOrEmpty(dir))
            {
                string pyw = Path.Combine(dir, "pythonw.exe");
                if (File.Exists(pyw)) return pyw;
            }
            return pyPath;
        }
        catch { }
        return null;
    }

    static bool HasTkinter(string pythonExe)
    {
        try
        {
            string dir = Path.GetDirectoryName(pythonExe);
            if (string.IsNullOrEmpty(dir)) return false;
            if (File.Exists(Path.Combine(dir, "DLLs", "_tkinter.pyd")) || File.Exists(Path.Combine(dir, "_tkinter.pyd")))
                return true;

            string parent = Path.GetDirectoryName(dir);
            if (!string.IsNullOrEmpty(parent))
            {
                if (File.Exists(Path.Combine(parent, "DLLs", "_tkinter.pyd")))
                    return true;
                string cfg = Path.Combine(parent, "pyvenv.cfg");
                if (File.Exists(cfg))
                {
                    foreach (string line in File.ReadAllLines(cfg))
                    {
                        Match m = Regex.Match(line, @"^\s*home\s*=\s*(.+)$", RegexOptions.IgnoreCase);
                        if (m.Success)
                        {
                            string baseHome = m.Groups[1].Value.Trim().Trim('"');
                            if (File.Exists(Path.Combine(baseHome, "DLLs", "_tkinter.pyd")) || File.Exists(Path.Combine(baseHome, "_tkinter.pyd")))
                                return true;
                        }
                    }
                }
            }
        }
        catch { }
        return false;
    }

    static bool HasTorchPackage(string pythonExe)
    {
        try
        {
            string dir = Path.GetDirectoryName(pythonExe);
            if (string.IsNullOrEmpty(dir)) return false;
            if (Directory.Exists(Path.Combine(dir, "Lib", "site-packages", "torch"))) return true;
            string parent = Path.GetDirectoryName(dir);
            if (!string.IsNullOrEmpty(parent) && Directory.Exists(Path.Combine(parent, "Lib", "site-packages", "torch")))
                return true;
        }
        catch { }
        return false;
    }

    static string[] GetAllAvailableDrives()
    {
        var drives = new List<string>();
        try
        {
            foreach (DriveInfo d in DriveInfo.GetDrives())
            {
                if (d.IsReady && (d.DriveType == DriveType.Fixed || d.DriveType == DriveType.Removable || d.DriveType == DriveType.Network))
                {
                    drives.Add(d.RootDirectory.FullName.TrimEnd('\\'));
                }
            }
        }
        catch { }
        if (drives.Count == 0)
        {
            drives.AddRange(new[] { "C:", "D:", "E:", "F:" });
        }
        return drives.ToArray();
    }

    static string ResolveGuiPython(string rootDir)
    {
        // 1. 项目包内 ./venv 或 runtime（必须具备 Tkinter）
        foreach (string rel in new[] { @"venv\Scripts\python.exe", @".venv\Scripts\python.exe", @"runtime\venv\Scripts\python.exe" })
        {
            string cand = PreferPythonw(Path.Combine(rootDir, rel));
            if (!string.IsNullOrEmpty(cand) && HasTkinter(cand) && HasTorchPackage(cand)) return cand;
        }
        string rtPy = Path.Combine(rootDir, "runtime", "python");
        if (Directory.Exists(rtPy))
        {
            try
            {
                foreach (string py in Directory.GetFiles(rtPy, "python.exe", SearchOption.AllDirectories))
                {
                    string cand = PreferPythonw(py);
                    if (!string.IsNullOrEmpty(cand) && HasTkinter(cand)) return cand;
                }
            }
            catch { }
        }

        // 2. 完整自带 Tk + Torch 的便携环境（例如秋叶等完整 venv / local_config）
        string envPy = Environment.GetEnvironmentVariable("COMFYUI_PYTHON");
        if (!string.IsNullOrWhiteSpace(envPy))
        {
            string cand = PreferPythonw(envPy.Trim().Trim('"'));
            if (!string.IsNullOrEmpty(cand) && HasTkinter(cand)) return cand;
        }

        string savedModelsDir = ReadJsonStringField(Path.Combine(rootDir, "local_config.json"), "comfy_models_dir");
        if (!string.IsNullOrWhiteSpace(savedModelsDir) && Directory.Exists(savedModelsDir))
        {
            var probeRoots = new List<string>();
            try
            {
                DirectoryInfo cur = new DirectoryInfo(savedModelsDir);
                for (int depth = 0; depth < 3 && cur != null; depth++)
                {
                    probeRoots.Add(cur.FullName);
                    cur = cur.Parent;
                }
            }
            catch { }
            foreach (string baseDir in probeRoots)
            {
                foreach (string rel in new[] { @"python\python.exe", @"python_embeded\python.exe", @"venv\Scripts\python.exe" })
                {
                    string cand = PreferPythonw(Path.Combine(baseDir, rel));
                    if (!string.IsNullOrEmpty(cand) && HasTkinter(cand) && HasTorchPackage(cand)) return cand;
                }
            }
        }

        // 3. 项目包内 venv（无 Torch 的纯云端轻量化 venv 也可用）
        string lightVenv = PreferPythonw(Path.Combine(rootDir, "venv", "Scripts", "python.exe"));
        if (!string.IsNullOrEmpty(lightVenv) && HasTkinter(lightVenv)) return lightVenv;

        // 4. 全盘便携整合包带 Tk 的环境
        foreach (string drv in GetAllAvailableDrives())
        {
            foreach (string rel in new[] { @"ComfyUI_windows_portable\python_embeded\python.exe", @"ComfyUI\python\python.exe" })
            {
                string cand = PreferPythonw(drv + "\\" + rel);
                if (!string.IsNullOrEmpty(cand) && HasTkinter(cand) && HasTorchPackage(cand)) return cand;
            }
        }

        // 5. 系统 PATH 与注册表安装的标准 64 位 Python（必然自带完整 Tkinter）
        string sysPy = ResolveSystemPython();
        if (!string.IsNullOrEmpty(sysPy) && HasTkinter(sysPy)) return sysPy;

        return null;
    }

    static string ResolveSystemPython()
    {
        string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
        foreach (string exeName in new[] { "pythonw.exe", "python.exe" })
        {
            foreach (string dir in pathEnv.Split(';'))
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    string cleanDir = dir.Trim().Trim('"');
                    if (cleanDir.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) >= 0) continue;
                    string full = Path.Combine(cleanDir, exeName);
                    string resolved = PreferPythonw(full);
                    if (!string.IsNullOrEmpty(resolved) && HasTkinter(resolved)) return resolved;
                }
                catch { }
            }
        }

        RegistryKey[] roots = new[] { Registry.CurrentUser, Registry.LocalMachine };
        foreach (RegistryKey hive in roots)
        {
            try
            {
                using (RegistryKey pyCore = hive.OpenSubKey(@"SOFTWARE\Python\PythonCore"))
                {
                    if (pyCore == null) continue;
                    string[] versions = pyCore.GetSubKeyNames();
                    Array.Sort(versions, StringComparer.OrdinalIgnoreCase);
                    Array.Reverse(versions);
                    foreach (string ver in versions)
                    {
                        using (RegistryKey ip = pyCore.OpenSubKey(ver + @"\InstallPath"))
                        {
                            if (ip == null) continue;
                            string exePath = ip.GetValue("ExecutablePath") as string;
                            string resolved = PreferPythonw(exePath);
                            if (!string.IsNullOrEmpty(resolved) && HasTkinter(resolved)) return resolved;

                            string installDir = ip.GetValue("") as string;
                            if (!string.IsNullOrEmpty(installDir))
                            {
                                resolved = PreferPythonw(Path.Combine(installDir, "python.exe"));
                                if (!string.IsNullOrEmpty(resolved) && HasTkinter(resolved)) return resolved;
                            }
                        }
                    }
                }
            }
            catch { }
        }

        return null;
    }

    static string ReadJsonStringField(string jsonPath, string fieldName)
    {
        try
        {
            if (!File.Exists(jsonPath)) return null;
            string text = File.ReadAllText(jsonPath, System.Text.Encoding.UTF8);
            string pattern = "\"" + Regex.Escape(fieldName) + "\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"";
            Match m = Regex.Match(text, pattern);
            if (!m.Success) return null;
            return Regex.Unescape(m.Groups[1].Value);
        }
        catch
        {
            return null;
        }
    }
}
