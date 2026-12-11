using System;
using System.Diagnostics;
using System.Globalization;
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
            public Request Request;
            public Exception ParseError;
            public readonly ManualResetEventSlim Ready = new ManualResetEventSlim();
            public string Response;
            public long Received, Queued, Taken, Physics, Observe, Encode;
            public double ParseMs;
            public bool Profile;
            public int Collections, Disconnects;
            public int RoomObjects = -1, AbstractEntities = -1, ArenaPlayers = -1;

            internal string ProfileJson()
            {
                return string.Format(CultureInfo.InvariantCulture,
                    ",\"profile\":{{\"receive_ms\":{0:F6},\"parse_ms\":{1:F6}," +
                    "\"queue_ms\":{2:F6},\"main_ms\":{3:F6},\"physics_ms\":{4:F6}," +
                    "\"observe_ms\":{5:F6},\"encode_ms\":{6:F6},\"gc0_count\":{7}," +
                    "\"disconnects\":{8},\"room_objects\":{9},\"abstract_entities\":{10},\"arena_players\":{11}" + "}}}}",
                    Ms(Queued - Received) - ParseMs, ParseMs, Ms(Taken - Queued), Ms(Encode - Taken),
                    Ms(Physics), Ms(Observe), Ms(Encoded - Encode), Collections, Disconnects,
                    RoomObjects, AbstractEntities, ArenaPlayers);
            }

            public long Encoded;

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

        private readonly string token;
        private readonly string ping;

        internal static double Ms(long ticks) => ticks * (1000d / Stopwatch.Frequency);

        internal Transport(int port, string token, string version)
        {
            this.token = token;
            ping = WireJson.Encode(new Reply { game_version = version });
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
                                string line = ReadLine(reader, out long received);
                                if (line == null) break;
                                var call = new Call { Received = received };
                                long parse = Stopwatch.GetTimestamp();
                                try { call.Request = WireJson.Decode<Request>(line); }
                                catch (Exception e) { call.ParseError = e; }
                                call.Queued = Stopwatch.GetTimestamp();
                                call.ParseMs = Ms(call.Queued - parse);
                                var request = call.Request;
                                call.Profile = request?.profile ?? false;
                                if (request?.schema == 1 && request.token == token && request.op == "ping")
                                {
                                    call.Disconnects = Disconnects;
                                    call.Taken = call.Encode = call.Encoded = call.Queued;
                                    Send(stream, call, ping);
                                    continue;
                                }
                                Interlocked.Exchange(ref slot, call);
                                while (!stopping && !call.Ready.Wait(100)) { }
                                if (stopping) break;
                                Send(stream, call, call.Response);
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

        private static void Send(Stream stream, Call call, string response)
        {
            string line = call.Profile ? response.Substring(0, response.Length - 1) + call.ProfileJson() : response;
            var bytes = Encoding.UTF8.GetBytes(line + "\n");
            stream.Write(bytes, 0, bytes.Length);
        }

        private static string ReadLine(Stream stream, out long received)
        {
            received = 0;
            using (var bytes = new MemoryStream())
            {
                while (bytes.Length <= MaxRequestBytes)
                {
                    int next = stream.ReadByte();
                    if (received == 0) received = Stopwatch.GetTimestamp();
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
