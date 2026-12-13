using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class YuE2Launcher
{
    [STAThread]
    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        Console.Title = "T8star-Aix - T8 音乐工作室";

        bool noPause = HasArgument(args, "--no-pause") || Console.IsInputRedirected;
        bool noBrowser = HasArgument(args, "--no-browser");
        bool noSwitch = HasArgument(args, "--no-switch");
        int port = 8189;
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], "--port", StringComparison.OrdinalIgnoreCase))
            {
                if (++i >= args.Length || !int.TryParse(args[i], out port) || port < 1024 || port > 65535)
                    return Finish(5, "[启动失败] --port 需要 1024–65535 之间的端口。", noPause);
            }
        }
        string kitRoot = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string script = Path.Combine(kitRoot, "scripts", "start_local.ps1");
        if (!File.Exists(script))
            script = Path.Combine(kitRoot, "scripts", "start_webui.ps1");
        string runtime = Path.Combine(kitRoot, "runtime", "python.exe");

        Console.WriteLine();
        Console.WriteLine("T8 音乐工作室 · YuE2 / ACE Flash");
        Console.WriteLine("制作者 By B站UP主:T8star-Aix");
        Console.WriteLine();

        if (!File.Exists(script))
            return Finish(2, "[启动失败] 找不到启动脚本，请完整解压整合包后再运行。", noPause);
        if (!File.Exists(runtime))
            return Finish(3, "[启动失败] 运行环境不完整，请确认压缩包已完整解压。", noPause);

        string powerShell = ResolvePowerShell(Environment.GetFolderPath(Environment.SpecialFolder.Windows));
        if (powerShell == null)
            return Finish(6, "[启动失败] 找不到 Windows PowerShell 系统组件（Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe）。请修复系统组件后重试；不需要修改 PATH 或重新下载音乐模型。", noPause);

        Console.WriteLine("[T8 Studio] 正在启动本地工作室，请稍候...");
        ProcessStartInfo startInfo = new ProcessStartInfo();
        startInfo.FileName = powerShell;
        startInfo.Arguments = "-NoProfile -ExecutionPolicy Bypass -File \"" + script + "\"" + (noBrowser ? " -NoBrowser" : "") + " -Port " + port + (noSwitch ? " -NoSwitch" : "");
        startInfo.WorkingDirectory = kitRoot;
        startInfo.UseShellExecute = false;
        startInfo.CreateNoWindow = noPause;

        try
        {
            using (Process process = Process.Start(startInfo))
            {
                process.WaitForExit();
                if (process.ExitCode != 0)
                    return Finish(process.ExitCode, "[启动失败] 请根据上方提示处理，详细日志位于 logs\\server.stderr.log。", noPause);
            }
        }
        catch (Exception exception)
        {
            return Finish(4, "[启动失败] " + exception.Message, noPause);
        }

        Console.WriteLine();
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("[启动成功] 本地工作室地址：http://127.0.0.1:" + port);
        Console.ResetColor();
        Console.WriteLine("关闭此窗口不会停止后台服务；需要停止时请运行“停止本地服务.ps1”。");
        // The service keeps running in its own process.  Exit immediately after a
        // successful launch so Windows does not keep YuE2-T8.exe locked while the
        // browser installs a code update.  Failures still pause for readability.
        return Finish(0, null, true);
    }

    private static string ResolvePowerShell(string windowsDirectory)
    {
        if (string.IsNullOrEmpty(windowsDirectory)) return null;
        // Sysnative reaches native PowerShell from a 32-bit launcher on 64-bit Windows.
        foreach (string system in new string[] { "Sysnative", "System32" })
        {
            string executable = Path.Combine(windowsDirectory, system, "WindowsPowerShell", "v1.0", "powershell.exe");
            if (File.Exists(executable)) return executable;
        }
        return null;
    }

    private static bool HasArgument(string[] args, string expected)
    {
        foreach (string argument in args)
            if (string.Equals(argument, expected, StringComparison.OrdinalIgnoreCase))
                return true;
        return false;
    }

    private static int Finish(int exitCode, string message, bool noPause)
    {
        if (!string.IsNullOrEmpty(message))
        {
            Console.WriteLine();
            Console.ForegroundColor = exitCode == 0 ? ConsoleColor.Green : ConsoleColor.Red;
            Console.WriteLine(message);
            Console.ResetColor();
        }
        if (!noPause)
        {
            Console.WriteLine();
            Console.Write("按任意键关闭此窗口...");
            Console.ReadKey(true);
        }
        return exitCode;
    }
}
