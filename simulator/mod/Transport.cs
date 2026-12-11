using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace SlugReach
{
    // One ordered request stream. Only the Unity thread touches game objects.
    internal sealed class Transport : IDisposable
    {
        internal sealed class Call
        {
            public string Line;
            public readonly ManualResetEventSlim Ready = new ManualResetEventSlim();
            public string Response;

            public void Complete(string response)
            {
                Response = response;
                Ready.Set();
            }
        }

        private const int MaxRequestBytes = 32768;
        private readonly TcpListener listener;
        private readonly Thread thread;
        private Call slot;
        private TcpClient active;
        private volatile bool stopping;
        private int disconnects;
        internal int Disconnects => Volatile.Read(ref disconnects);

        internal Transport(int port)
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start(1);
            thread = new Thread(Run) { IsBackground = true, Name = "SlugReach TCP" };
            thread.Start();
        }

        internal Call Take() => Interlocked.Exchange(ref slot, null);

        private void Run()
        {
            while (!stopping)
            {
                try
                {
                    using (var client = listener.AcceptTcpClient())
                    {
                        active = client;
                        if (stopping) return;
                        client.NoDelay = true;
                        client.SendTimeout = 10000;
                        using (var stream = client.GetStream())
                        using (var reader = new BufferedStream(stream, 4096))
                        {
                            while (!stopping)
                            {
                                string line = ReadLine(reader);
                                if (line == null) break;
                                var call = new Call { Line = line };
                                Interlocked.Exchange(ref slot, call);
                                while (!stopping && !call.Ready.Wait(100)) { }
                                if (stopping) break;
                                var bytes = Encoding.UTF8.GetBytes(call.Response + "\n");
                                stream.Write(bytes, 0, bytes.Length);
                            }
                        }
                    }
                }
                catch (IOException) { } // A dropped connection does not resume simulation.
                catch (SocketException) { }
                catch (ObjectDisposedException) { }
                finally
                {
                    if (active != null) Interlocked.Increment(ref disconnects);
                    active = null;
                }
            }
        }

        private static string ReadLine(Stream stream)
        {
            using (var bytes = new MemoryStream())
            {
                while (bytes.Length <= MaxRequestBytes)
                {
                    int next = stream.ReadByte();
                    if (next == -1) return null;
                    if (next == '\n') return Encoding.UTF8.GetString(bytes.GetBuffer(), 0, (int)bytes.Length);
                    bytes.WriteByte((byte)next);
                }
                throw new IOException("Request too large.");
            }
        }

        public void Dispose()
        {
            stopping = true;
            listener.Stop();
            active?.Close();
            thread.Join(500);
        }
    }
}
