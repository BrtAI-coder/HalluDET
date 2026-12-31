using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Threading;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try
        {
            string exe = Application.ExecutablePath;
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HalluGuard", "r");
            string destination;
            using (var mutex = new Mutex(false, @"Local\HalluGuardRuntime"))
            {
                try { mutex.WaitOne(); }
                catch (AbandonedMutexException) {}
                try
                {
                    using (var archive = ZipFile.OpenRead(exe))
                    {
                        string version;
                        using (var reader = new StreamReader(archive.GetEntry("build-id.txt").Open()))
                            version = reader.ReadToEnd().Trim();
                        if (!System.Text.RegularExpressions.Regex.IsMatch(version, @"^[A-Za-z0-9_-]+$"))
                            throw new InvalidDataException("Invalid package version.");
                        destination = Path.Combine(root, version);
                        if (!File.Exists(Path.Combine(destination, "build-id.txt")))
                            Install(archive, destination);
                    }
                }
                finally { mutex.ReleaseMutex(); }
            }
            var start = new ProcessStartInfo
            {
                FileName = Path.Combine(destination, "pythonw.exe"),
                Arguments = "\""+Path.Combine(destination, "app", "main.py")+"\"",
                WorkingDirectory = Path.Combine(destination, "app"),
                UseShellExecute = false,
                CreateNoWindow = true
            };
            start.EnvironmentVariables.Remove("PYTHONHOME");
            start.EnvironmentVariables.Remove("PYTHONPATH");
            start.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            start.EnvironmentVariables["HALLUGUARD_LAUNCH_DIR"] = Path.GetDirectoryName(exe);
            Process.Start(start);
        }
        catch (Exception ex)
        {
            MessageBox.Show("HalluGuard başlatılamadı.\n\n" + ex.Message, "HalluGuard", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    static void Install(ZipArchive archive, string destination)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(destination));
        string temporary = Path.Combine(Path.GetDirectoryName(destination), "t-" + Guid.NewGuid().ToString("N").Substring(0, 8));
        string prefix = Path.GetFullPath(temporary) + Path.DirectorySeparatorChar;
        using (var window = new Form())
        using (var label = new Label())
        using (var bar = new ProgressBar())
        {
            window.Text = "HalluGuard · İlk kurulum";
            window.ClientSize = new System.Drawing.Size(450, 120);
            window.FormBorderStyle = FormBorderStyle.FixedDialog;
            window.StartPosition = FormStartPosition.CenterScreen;
            window.ControlBox = false;
            label.SetBounds(22, 16, 410, 43);
            label.Text = "Yerel çalışma ortamı hazırlanıyor...";
            bar.SetBounds(22, 72, 406, 22);
            bar.Maximum = 1000;
            window.Controls.Add(label);
            window.Controls.Add(bar);
            window.Show();
            Application.DoEvents();
            try
            {
                long total = 0, completed = 0;
                foreach (var entry in archive.Entries) total += entry.Length;
                var buffer = new byte[1024 * 1024];
                foreach (var entry in archive.Entries)
                {
                    string target = Path.GetFullPath(Path.Combine(temporary, entry.FullName));
                    if (!target.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("Invalid package path.");
                    if (entry.Name.Length == 0) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    using (var source = entry.Open())
                    using (var output = File.Create(target))
                    {
                        int count;
                        while ((count = source.Read(buffer, 0, buffer.Length)) != 0)
                        {
                            output.Write(buffer, 0, count);
                            completed += count;
                            bar.Value = (int)(completed * 1000 / Math.Max(total, 1));
                            Application.DoEvents();
                        }
                    }
                }
                Directory.Move(temporary, destination);
            }
            finally
            {
                if (Directory.Exists(temporary)) Directory.Delete(temporary, true);
                window.Close();
            }
        }
    }
}

