param([switch]$ValidateOnly)

# Input is JSON on stdin, never interpolated into PowerShell source.
# No Remove-Item/File.Delete fallback: native recycling must be confirmed.
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)

try {
    Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;

namespace TranscriberRecycle {
    [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IShellItem {
        void BindToHandler(IntPtr context, ref Guid handler, ref Guid iid, out IntPtr result);
        void GetParent(out IShellItem parent);
        void GetDisplayName(uint kind, out IntPtr name);
        void GetAttributes(uint mask, out uint attributes);
        void Compare(IShellItem other, uint hint, out int order);
    }

    [ComVisible(true), Guid("04B0F1A7-9490-44BC-96E1-4296A31252E2"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IProgressSink {
        [PreserveSig] int StartOperations();
        [PreserveSig] int FinishOperations(int result);
        [PreserveSig] int PreRenameItem(uint flags, IShellItem item, [MarshalAs(UnmanagedType.LPWStr)] string name);
        [PreserveSig] int PostRenameItem(uint flags, IShellItem item, [MarshalAs(UnmanagedType.LPWStr)] string name, int result, IShellItem created);
        [PreserveSig] int PreMoveItem(uint flags, IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name);
        [PreserveSig] int PostMoveItem(uint flags, IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name, int result, IShellItem created);
        [PreserveSig] int PreCopyItem(uint flags, IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name);
        [PreserveSig] int PostCopyItem(uint flags, IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name, int result, IShellItem created);
        [PreserveSig] int PreDeleteItem(uint flags, IShellItem item);
        [PreserveSig] int PostDeleteItem(uint flags, IShellItem item, int result, IShellItem recycled);
        [PreserveSig] int PreNewItem(uint flags, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name);
        [PreserveSig] int PostNewItem(uint flags, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name, [MarshalAs(UnmanagedType.LPWStr)] string template, uint attributes, int result, IShellItem created);
        [PreserveSig] int UpdateProgress(uint total, uint done);
        [PreserveSig] int ResetTimer();
        [PreserveSig] int PauseTimer();
        [PreserveSig] int ResumeTimer();
    }

    [ComImport, Guid("947AAB5F-0A5C-4C13-B4D6-4BF7836FC9F8"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IFileOperation {
        void Advise(IProgressSink sink, out uint cookie);
        void Unadvise(uint cookie);
        void SetOperationFlags(uint flags);
        void SetProgressMessage([MarshalAs(UnmanagedType.LPWStr)] string message);
        void SetProgressDialog(IntPtr dialog);
        void SetProperties(IntPtr properties);
        void SetOwnerWindow(IntPtr owner);
        void ApplyPropertiesToItem(IShellItem item);
        void ApplyPropertiesToItems([MarshalAs(UnmanagedType.IUnknown)] object items);
        void RenameItem(IShellItem item, [MarshalAs(UnmanagedType.LPWStr)] string name, IProgressSink sink);
        void RenameItems([MarshalAs(UnmanagedType.IUnknown)] object items, [MarshalAs(UnmanagedType.LPWStr)] string name);
        void MoveItem(IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name, IProgressSink sink);
        void MoveItems([MarshalAs(UnmanagedType.IUnknown)] object items, IShellItem destination);
        void CopyItem(IShellItem item, IShellItem destination, [MarshalAs(UnmanagedType.LPWStr)] string name, IProgressSink sink);
        void CopyItems([MarshalAs(UnmanagedType.IUnknown)] object items, IShellItem destination);
        void DeleteItem(IShellItem item, IProgressSink sink);
        void DeleteItems([MarshalAs(UnmanagedType.IUnknown)] object items);
        void NewItem(IShellItem destination, uint attributes, [MarshalAs(UnmanagedType.LPWStr)] string name, [MarshalAs(UnmanagedType.LPWStr)] string template, IProgressSink sink);
        void PerformOperations();
        void GetAnyOperationsAborted([MarshalAs(UnmanagedType.Bool)] out bool aborted);
    }

    [ComImport, Guid("3AD05575-8857-4850-9277-11B85BDB8E09")]
    public class FileOperation {}

    [ComVisible(true), ClassInterface(ClassInterfaceType.None)]
    public sealed class RecycleSink : IProgressSink {
        const int Abort = unchecked((int)0x80004004);
        readonly string path, hash;
        readonly long size;
        readonly DateTime cutoff;
        public bool Recycled;
        public string Failure;
        public RecycleSink(string path, string hash, long size, DateTime cutoff) {
            this.path = path; this.hash = hash; this.size = size; this.cutoff = cutoff;
        }
        public int PreDeleteItem(uint flags, IShellItem item) {
            try {
                // Refuse a permanent-delete operation before it starts.
                if ((flags & 0x80) == 0)
                    throw new IOException("Windows did not offer recycling; operation refused.");
                IntPtr name;
                item.GetDisplayName(0x80058000, out name); // SIGDN_FILESYSPATH
                string actual;
                try { actual = Marshal.PtrToStringUni(name); }
                finally { Marshal.FreeCoTaskMem(name); }
                if (!String.Equals(Path.GetFullPath(actual), path, StringComparison.OrdinalIgnoreCase))
                    throw new IOException("Shell item no longer matches the verified recording.");
                Native.Verify(path, hash, size, cutoff);
                return 0;
            } catch (Exception error) { Failure = error.Message; return Abort; }
        }
        public int PostDeleteItem(uint flags, IShellItem item, int result, IShellItem recycled) {
            Recycled = result >= 0 && recycled != null;
            if (!Recycled) {
                Failure = "Windows did not confirm a Recycle Bin item (HRESULT " + result + ").";
                return result < 0 ? result : Abort;
            }
            return 0;
        }
        public int StartOperations() { return 0; }
        public int FinishOperations(int result) { return 0; }
        public int UpdateProgress(uint total, uint done) { return 0; }
        public int ResetTimer() { return 0; }
        public int PauseTimer() { return 0; }
        public int ResumeTimer() { return 0; }
        // This helper is authorized for exactly one recycle, no other mutations.
        public int PreRenameItem(uint f, IShellItem i, string n) { return Abort; }
        public int PostRenameItem(uint f, IShellItem i, string n, int r, IShellItem c) { return 0; }
        public int PreMoveItem(uint f, IShellItem i, IShellItem d, string n) { return Abort; }
        public int PostMoveItem(uint f, IShellItem i, IShellItem d, string n, int r, IShellItem c) { return 0; }
        public int PreCopyItem(uint f, IShellItem i, IShellItem d, string n) { return Abort; }
        public int PostCopyItem(uint f, IShellItem i, IShellItem d, string n, int r, IShellItem c) { return 0; }
        public int PreNewItem(uint f, IShellItem d, string n) { return Abort; }
        public int PostNewItem(uint f, IShellItem d, string n, string t, uint a, int r, IShellItem c) { return 0; }
    }

    public static class Native {
        [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = true)]
        static extern int SHCreateItemFromParsingName(string path, IntPtr context, ref Guid iid, out IShellItem item);

        public static void Verify(string path, string expected, long size, DateTime cutoff) {
            // Fixed drives and removable drives (the USB voice recorder) are
            // eligible; network shares are not.
            if (!Regex.IsMatch(path, @"^[A-Za-z]:\\")) {
                throw new IOException("Not a local Windows drive path.");
            }
            DriveInfo drive = new DriveInfo(Path.GetPathRoot(path));
            if (drive.DriveType != DriveType.Fixed && drive.DriveType != DriveType.Removable)
                throw new IOException("Only local fixed or removable Windows drives are eligible.");
            FileInfo file = new FileInfo(path);
            if (!file.Exists || (file.Attributes & (FileAttributes.Directory | FileAttributes.ReparsePoint)) != 0)
                throw new IOException("Recording is missing, a directory or a reparse point.");
            for (DirectoryInfo parent = file.Directory; parent != null; parent = parent.Parent)
                if ((parent.Attributes & FileAttributes.ReparsePoint) != 0)
                    throw new IOException("Recording path contains a junction/symlink; operation refused.");
            if (file.Length != size || file.LastWriteTimeUtc >= cutoff.ToUniversalTime())
                throw new IOException("Recording size/age changed; operation refused.");
            long modified = file.LastWriteTimeUtc.Ticks;
            string actual;
            using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
            using (SHA256 sha = SHA256.Create())
                actual = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
            file.Refresh();
            if (!String.Equals(actual, expected, StringComparison.OrdinalIgnoreCase) ||
                !file.Exists || file.Length != size || file.LastWriteTimeUtc.Ticks != modified)
                throw new IOException("Recording SHA-256 changed; operation refused.");
        }

        public static void Recycle(string path, string expected, long size, DateTime cutoff) {
            if (Environment.OSVersion.Platform != PlatformID.Win32NT ||
                Environment.OSVersion.Version < new Version(6, 2))
                throw new PlatformNotSupportedException("Windows 8 or later is required for recycle-only operations.");
            if (!Regex.IsMatch(expected, @"\A[0-9a-fA-F]{64}\z"))
                throw new ArgumentException("A complete SHA-256 is required.");
            path = Path.GetFullPath(path);
            Verify(path, expected, size, cutoff);
            IFileOperation operation = (IFileOperation)new FileOperation();
            IShellItem item = null;
            try {
                // SILENT | NOCONFIRMATION | NOERRORUI | WANTNUKEWARNING |
                // RECYCLEONDELETE | EARLYFAILURE | ADDUNDORECORD.
                // WANTNUKEWARNING overrides blanket confirmation for destruction.
                operation.SetOperationFlags(0x0004 | 0x0010 | 0x0400 | 0x4000 |
                                            0x00080000 | 0x00100000 | 0x20000000 |
                                            0x40);
                Guid iid = typeof(IShellItem).GUID;
                Marshal.ThrowExceptionForHR(SHCreateItemFromParsingName(path, IntPtr.Zero, ref iid, out item));
                RecycleSink sink = new RecycleSink(path, expected, size, cutoff);
                operation.DeleteItem(item, sink);
                operation.PerformOperations();
                bool aborted;
                operation.GetAnyOperationsAborted(out aborted);
                if (aborted || !sink.Recycled)
                    throw new IOException(sink.Failure ?? "Windows recycling was aborted or not confirmed.");
            } finally {
                if (item != null) Marshal.ReleaseComObject(item);
                Marshal.ReleaseComObject(operation);
            }
        }
    }
}
'@
    if ($ValidateOnly) {
        '{"validated":true}'
        exit 0
    }
    $request = [Console]::In.ReadToEnd() | ConvertFrom-Json
    [TranscriberRecycle.Native]::Recycle(
        [string]$request.path, [string]$request.sha256,
        [long]$request.size_bytes, [datetime]$request.cutoff_utc)
    '{"recycled":true,"method":"Windows IFileOperation"}'
    exit 0
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
