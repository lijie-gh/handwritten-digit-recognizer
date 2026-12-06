using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

static class Program
{
    // 更新程序时改这个版本号，启动器会重新解压到新的缓存目录
    const string Ver = "1.1.0";

    [STAThread]
    static void Main(string[] args)
    {
        string exeDir = Path.GetDirectoryName(Application.ExecutablePath);
        string root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HandDigit");
        string app = Path.Combine(root, "app-" + Ver);
        string flag = Path.Combine(app, ".ok");

        if (!File.Exists(flag))
        {
            try
            {
                Directory.CreateDirectory(app);
                Extract(app);
                File.WriteAllText(flag, Ver);
            }
            catch (Exception e)
            {
                MessageBox.Show("解压运行时失败：\n" + e.Message, "手写数字识别",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
        }

        string inner = Path.Combine(app, "手写数字识别.exe");
        string model = Path.Combine(exeDir, "model.onnx");
        var psi = new ProcessStartInfo(inner);
        psi.WorkingDirectory = app;
        psi.Arguments = "--model \"" + model + "\" " + string.Join(" ", args);
        try
        {
            Process.Start(psi);
        }
        catch (Exception e)
        {
            MessageBox.Show("启动失败：\n" + e.Message, "手写数字识别",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    static void Extract(string app)
    {
        var form = new SplashForm();
        form.Show();
        Application.DoEvents();
        using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
        using (var zip = new ZipArchive(s, ZipArchiveMode.Read))
        {
            int i = 0, n = zip.Entries.Count;
            foreach (var e in zip.Entries)
            {
                string dst = Path.Combine(app, e.FullName.Replace('/', '\\'));
                if (e.FullName.EndsWith("/"))
                {
                    Directory.CreateDirectory(dst);
                }
                else
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(dst));
                    e.ExtractToFile(dst, true);
                }
                i++;
                if (i % 40 == 0 || i == n)
                {
                    form.SetProgress(i * 100 / n);
                    Application.DoEvents();
                }
            }
        }
        form.Close();
    }
}

class SplashForm : Form
{
    ProgressBar bar;
    Label tip;

    public SplashForm()
    {
        Text = "手写数字识别";
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(420, 150);
        BackColor = Color.FromArgb(243, 243, 243);
        ShowInTaskbar = true;

        var title = new Label();
        title.Text = "手写数字识别";
        title.Font = new Font("Microsoft YaHei UI", 18F, FontStyle.Bold);
        title.ForeColor = Color.FromArgb(27, 27, 27);
        title.AutoSize = true;
        title.Location = new Point(28, 26);
        Controls.Add(title);

        tip = new Label();
        tip.Text = "首次启动，正在准备运行时…";
        tip.Font = new Font("Microsoft YaHei UI", 9F);
        tip.ForeColor = Color.FromArgb(107, 107, 107);
        tip.AutoSize = true;
        tip.Location = new Point(30, 76);
        Controls.Add(tip);

        bar = new ProgressBar();
        bar.Minimum = 0;
        bar.Maximum = 100;
        bar.Location = new Point(30, 106);
        bar.Size = new Size(360, 6);
        Controls.Add(bar);

        var line = new Panel();
        line.BackColor = Color.FromArgb(0, 103, 192);
        line.Location = new Point(30, 104);
        line.Size = new Size(70, 3);
        Controls.Add(line);

        Paint += delegate(object s, PaintEventArgs pe)
        {
            pe.Graphics.DrawRectangle(new Pen(Color.FromArgb(214, 214, 214)), 0, 0, Width - 1, Height - 1);
        };
    }

    public void SetProgress(int p)
    {
        if (p < 0) p = 0;
        if (p > 100) p = 100;
        bar.Value = p;
        if (p >= 100) tip.Text = "正在启动…";
    }
}
