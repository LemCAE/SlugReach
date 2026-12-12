using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using BepInEx;
using RWCustom;
using UnityEngine;
using UnityEngine.Rendering;

namespace SlugReach
{
    [BepInPlugin("slugreach.lab", "SlugReach Lab", "0.1.0")]
    public sealed class Plugin : BaseUnityPlugin
    {
        private const int MaxTicks = 4096;
        private const int NormalFrameRate = 60, TrainingFrameRate = 240;
        private static readonly Regex RoomName = new Regex(@"\ALAB_[A-Z0-9_]{1,32}\z");
        private static readonly Control Neutral = new Control();
        private Transport transport;
        private Transport.Call pending;
        private Request reset;
        private Stopwatch operation, loading;
        private ProcessManager manager;
        private RainWorldGame lab;
        private RoomConfig config;
        private string rooms, token, version, mode = "debug";
        private Control action = Neutral;
        private List<Observation> frames;
        private readonly List<TickEvent> events = new List<TickEvent>();
        private bool paused = true, ready, transitioning, awaitingConstruction;
        private int tick, remaining, executed, unityFrames, drawCalls, renderFrames, frame;
        private float accumulator;
        private string thrown, throwMode, lastRoom;
        private bool lastShortcut;
        private int lastDisconnect, originalFrameRate, originalVSync;
        private bool legacyTiming, retainLabels, slowLoad;
        private static readonly System.Reflection.FieldInfo UpdateSignal = typeof(Futile).GetField(
            "SignalUpdate", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        private ResetMetrics metrics;
        private int serial;
        private readonly Queue<(WeakReference room, WeakReference player)> retired = new Queue<(WeakReference, WeakReference)>();

        private void Awake()
        {
            token = Environment.GetEnvironmentVariable("SLUGREACH_TOKEN");
            rooms = Environment.GetEnvironmentVariable("SLUGREACH_ROOMS");
            if (string.IsNullOrEmpty(token) || !Directory.Exists(rooms)) return;
            rooms = Path.GetFullPath(rooms);
            version = File.ReadAllText(Path.Combine(Application.streamingAssetsPath, "GameVersion.txt")).Trim();
            if (version != "v1.11.8")
                throw new InvalidOperationException("SlugReach was built for Rain World v1.11.8.");
            retainLabels = Environment.GetEnvironmentVariable("SLUGREACH_RETAIN_LABELS") == "1";
            slowLoad = Environment.GetEnvironmentVariable("SLUGREACH_LOAD_60") == "1";
            legacyTiming = Environment.GetEnvironmentVariable("SLUGREACH_LEGACY_TIMING") == "1";
            transport = new Transport(int.Parse(Environment.GetEnvironmentVariable("SLUGREACH_PORT") ??
                "27844", CultureInfo.InvariantCulture), token, version);
            originalFrameRate = Application.targetFrameRate;
            originalVSync = QualitySettings.vSyncCount;
            Application.runInBackground = true;
            On.ProcessManager.Update += ManagerUpdate;
            On.MainLoopProcess.RawUpdate += Loop;
            On.AssetManager.HardCleanFutileAssets += Clean;
            On.RainWorldGame.ShutDownProcess += Shutdown;
            On.RainWorldGame.ctor += CreateGame;
            On.ArenaGameSession.SpawnPlayers += Spawn;
            On.CompetitiveGameSession.Initiate += InitiateArena;
            On.CompetitiveGameSession.ShouldSessionEnd += ShouldEndArena;
            On.WorldLoader.FindRoomFile += FindRoomFile;
            On.PlayerProgression.SaveProgression += SaveProgression;
            On.Player.ThrowObject += Throw;
            Logger.LogInfo("SlugReach laboratory bridge ready.");
        }

        private void OnDestroy()
        {
            if (transport == null) return;
            On.ProcessManager.Update -= ManagerUpdate;
            On.MainLoopProcess.RawUpdate -= Loop;
            On.AssetManager.HardCleanFutileAssets -= Clean;
            On.RainWorldGame.ShutDownProcess -= Shutdown;
            On.RainWorldGame.ctor -= CreateGame;
            On.ArenaGameSession.SpawnPlayers -= Spawn;
            On.CompetitiveGameSession.Initiate -= InitiateArena;
            On.CompetitiveGameSession.ShouldSessionEnd -= ShouldEndArena;
            On.WorldLoader.FindRoomFile -= FindRoomFile;
            On.PlayerProgression.SaveProgression -= SaveProgression;
            On.Player.ThrowObject -= Throw;
            OnDemandRendering.renderFrameInterval = 1;
            AudioListener.pause = false;
            Application.targetFrameRate = originalFrameRate;
            QualitySettings.vSyncCount = originalVSync;
            transport.Dispose();
        }

        private Player Cat => lab?.Players?.Count == 1 ? lab.Players[0].realizedCreature as Player : null;

        private void ManagerUpdate(On.ProcessManager.orig_Update orig, ProcessManager self, float dt)
        {
            manager = self;
            if (lastDisconnect != transport.Disconnects)
            {
                lastDisconnect = transport.Disconnects;
                paused = true;
                if (remaining == 0) action = Neutral;
            }
            if (pending == null)
            {
                pending = transport.Take();
                if (pending != null)
                {
                    pending.Taken = Stopwatch.GetTimestamp();
                    if (pending.Profile) pending.Collections = GC.CollectionCount(0);
                    try
                    {
                        if (pending.ParseError != null) throw pending.ParseError;
                        Dispatch(pending.Request);
                    }
                    catch (Exception e) { Fail(e); }
                }
            }
            try { orig(self, dt); }
            catch (Exception e)
            {
                if (!transitioning && pending == null) throw;
                Fail(e);
            }
            if (pending != null && operation != null && operation.Elapsed.TotalSeconds > 45)
                Fail(new TimeoutException("Game operation timed out."));
        }

        private Reply Status(bool observe = true) => new Reply
        {
            game_version = version, paused = paused, ready = ready && manager.currentMainLoop == lab, mode = mode,
            digital_axes = reset?.digital_axes == true,
            state = ready && observe ? Observe() : null
        };

        private void Dispatch(Request request)
        {
            if (request == null || request.schema != 1 || request.token != token)
                throw new ArgumentException("Invalid schema or session token.");
            switch (request.op)
            {
                case "main_ping": Complete(new Reply { game_version = version }); break;
                case "status": Complete(Status()); break;
                case "pause": paused = true; action = Neutral; Complete(Status()); break;
                case "resume":
                    RequireReady();
                    paused = false;
                    action = Neutral;
                    Complete(Status());
                    break;
                case "mode":
                    if (request.mode != "debug" && request.mode != "fast" && request.mode != "training")
                        throw new ArgumentException("Unknown execution mode.");
                    mode = request.mode;
                    if (ready) ApplyMode();
                    Complete(Status());
                    break;
                case "reset": BeginReset(request); break;
                case "terrain":
                    RequireReady();
                    var terrain = Status();
                    terrain.terrain = ReadTerrain(Cat.room ?? lab.cameras[0].room);
                    Complete(terrain);
                    break;
                case "step": BeginStep(request); break;
                default: throw new ArgumentException("Unknown operation.");
            }
        }

        private void ApplyMode()
        {
            int rate = mode == "training" && !legacyTiming ? TrainingFrameRate : NormalFrameRate;
            Application.targetFrameRate = rate;
            AudioListener.pause = mode == "training";
            OnDemandRendering.renderFrameInterval = mode == "training" ? rate / 2 : mode == "fast" ? 4 : 1;
        }

        private void RequireReady()
        {
            if (!ready || lab == null || manager.currentMainLoop != lab || Cat == null)
                throw new InvalidOperationException("Reset a lab room first.");
        }

        private void BeginReset(Request request)
        {
            if (manager.currentMainLoop == null || manager.upcomingProcess != null || manager.IsRunningAnyDialog)
                throw new InvalidOperationException("Game is starting or showing a dialog. Retry at the main menu.");
            if (manager.currentMainLoop is RainWorldGame current && current != lab)
                throw new InvalidOperationException("Leave the current non-lab game before resetting.");
            if (request.room == null || !RoomName.IsMatch(request.room))
                throw new ArgumentException("Use a generated LAB_ room.");
            var root = Path.Combine(rooms, request.room);
            foreach (var suffix in new[] { ".txt", "_1.png", ".json" })
                if (!File.Exists(root + suffix)) throw new FileNotFoundException("Missing room file " + request.room + suffix);
            var roomConfig = WireJson.Decode<RoomConfig>(File.ReadAllText(root + ".json"));
            if (roomConfig.schema != 1 || !(roomConfig.gravity >= 0 && roomConfig.gravity <= 3))
                throw new ArgumentException("Invalid room metadata.");
            if (!request.custom_spawn)
            {
                request.spawn_x = roomConfig.spawn_x;
                request.spawn_y = roomConfig.spawn_y;
            }
            var parts = File.ReadAllLines(root + ".txt")[1].Split(new[] { '|' })[0].Split(new[] { '*' });
            int width = int.Parse(parts[0], CultureInfo.InvariantCulture);
            int height = int.Parse(parts[1], CultureInfo.InvariantCulture);
            if (request.spawn_x < 1 || request.spawn_x >= width - 1 || request.spawn_y < 1 || request.spawn_y >= height - 1)
                throw new ArgumentException("Spawn tile is out of bounds.");
            if (request.character == "Survivor") request.character = "White";
            if (request.character == "Monk") request.character = "Yellow";
            if (request.character == "Hunter") request.character = "Red";
            if (request.character == null || new SlugcatStats.Name(request.character).Index < 0)
                throw new ArgumentException("Unknown or disabled slugcat class.");
            if (!ModManager.NewSlugcatsModule && request.character != "White" &&
                request.character != "Yellow" && request.character != "Red")
                throw new ArgumentException("Additional arena classes require the game's slugcat module.");
            request.items = request.items ?? Array.Empty<string>();
            if (request.items.Length > 2 || Array.Exists(request.items, s => s != "spear" && s != "rock"))
                throw new ArgumentException("Specify up to two items: spear or rock.");

            metrics = pending.Profile ? new ResetMetrics { id = ++serial } : null;
            if (metrics != null) UnityEngine.Debug.Log("SlugReach reset " + serial);
            config = roomConfig;
            reset = request;
            ready = false;
            paused = true;
            transitioning = awaitingConstruction = true;
            action = Neutral;
            tick = 0;
            accumulator = 0;
            lastShortcut = false;
            lastRoom = null;
            thrown = throwMode = null;
            operation = Stopwatch.StartNew();
            // Keep the native shutdown and initialization path, with a short visual fade in Training.
            manager.RequestMainProcessSwitch(ProcessManager.ProcessID.Game,
                mode == "training" && !legacyTiming ? 0.001f : 0.05f);
        }

        private void Shutdown(On.RainWorldGame.orig_ShutDownProcess orig, RainWorldGame game)
        {
            if (game != lab) { orig(game); return; }
            var timer = Stopwatch.StartNew();
            if (metrics != null)
            {
                if (retired.Count == 128) retired.Dequeue();
                retired.Enqueue((new WeakReference(Cat?.room), new WeakReference(Cat)));
            }
            orig(game);
            // Native shutdown hides these debug labels but leaves them parented to the global stage.
            var map = game.abstractSpaceVisualizer;
            int before = Futile.stage.GetChildCount();
            if (!retainLabels)
            {
                game.console?.infoText?.RemoveFromContainer();
                map?.infoText?.RemoveFromContainer();
                if (map?.communityLabels != null)
                    foreach (var label in map.communityLabels) label?.RemoveFromContainer();
            }
            if (metrics != null)
            {
                metrics.removed = before - Futile.stage.GetChildCount();
                metrics.shutdown_ms = timer.Elapsed.TotalMilliseconds;
            }
        }

        private void Clean(On.AssetManager.orig_HardCleanFutileAssets orig)
        {
            if (!transitioning || metrics == null) { orig(); return; }
            var timer = Stopwatch.StartNew();
            orig();
            metrics.clean_ms = timer.Elapsed.TotalMilliseconds;
        }

        private void CreateGame(On.RainWorldGame.orig_ctor orig, RainWorldGame self, ProcessManager process)
        {
            if (!transitioning) { orig(self, process); return; }
            lab = self;
            loading = Stopwatch.StartNew();
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = mode == "training" && !legacyTiming && !slowLoad
                ? TrainingFrameRate : NormalFrameRate;
            OnDemandRendering.renderFrameInterval = 1;
            UnityEngine.Random.InitState(reset.seed);
            var setup = new ArenaSetup.GameTypeSetup();
            setup.InitAsGameType(ArenaSetup.GameTypeID.Competitive);
            setup.wildLifeSetting = ArenaSetup.GameTypeSetup.WildLifeSetting.Off;
            setup.fliesSpawn = setup.levelItems = setup.rainWhenOnePlayerLeft = setup.savingAndLoadingSession = false;
            setup.sessionTimeLengthIndex = -1;
            var levels = new List<string> { reset.room };
            process.arenaSitting = new ArenaSitting(setup, new MultiplayerUnlocks(process.rainWorld.progression, levels));
            process.arenaSitting.levelPlaylist.Add(reset.room);
            process.arenaSitting.AddPlayerWithClass(0, new SlugcatStats.Name(reset.character));
            orig(self, process);
            if (metrics != null) metrics.construct_ms = loading.Elapsed.TotalMilliseconds;
            awaitingConstruction = false;
        }

        private bool SaveProgression(On.PlayerProgression.orig_SaveProgression orig, PlayerProgression self, bool maps, bool misc)
        {
            return transitioning || (lab != null && manager?.currentMainLoop == lab) || orig(self, maps, misc);
        }

        private string FindRoomFile(On.WorldLoader.orig_FindRoomFile orig, string name, bool url, string suffix, bool warn)
        {
            if (reset != null && string.Equals(reset.room, name, StringComparison.OrdinalIgnoreCase) &&
                (suffix == ".txt" || suffix == "_1.png" ||
                 (reset.room.StartsWith("LAB_P02_", StringComparison.OrdinalIgnoreCase) &&
                  (suffix == "_2.png" || suffix == "_3.png" || suffix == "_4.png"))))
            {
                string path = Path.Combine(rooms, reset.room + suffix);
                return url ? "file:///" + path.Replace('\\', '/') : path;
            }
            return orig(name, url, suffix, warn);
        }

        private sealed class Controller : Player.PlayerController
        {
            private readonly Plugin owner;
            public Controller(Plugin owner) { this.owner = owner; }
            public override Player.InputPackage GetInput()
            {
                Control a = owner.action;
                var input = new Player.InputPackage(false, Options.ControlSetup.Preset.None, a.x, a.y, a.jump, a.throw_item, a.grab, false, false);
                if (owner.reset?.digital_axes == true)
                {
                    // RWInput derives both fields from the same keyboard axes.
                    input.analogueDir = Vector2.ClampMagnitude(new Vector2(a.x, a.y), 1f);
                    input.downDiagonal = a.y < 0 ? a.x : 0;
                }
                return input;
            }
        }

        private void InitiateArena(On.CompetitiveGameSession.orig_Initiate orig, CompetitiveGameSession session)
        {
            // Arena ordinarily spawns at shortCutsReady, while background AI data may still be loading.
            if (session.game != lab || !transitioning || (session.room?.fullyLoaded == true && session.room.ReadyForPlayer))
                orig(session);
        }

        private bool ShouldEndArena(On.CompetitiveGameSession.orig_ShouldSessionEnd orig, CompetitiveGameSession session)
        {
            return (session.game != lab || !transitioning) && orig(session);
        }

        private void Spawn(On.ArenaGameSession.orig_SpawnPlayers orig, ArenaGameSession session, Room room, List<int> dens)
        {
            if (room.game != lab || !transitioning) { orig(session, room, dens); return; }
            UnityEngine.Random.InitState(reset.seed);
            lab.evenUpdate = false;
            room.gravity = config.gravity;
            var spawnTimer = Stopwatch.StartNew();
            var location = new WorldCoordinate(room.abstractRoom.index, reset.spawn_x, reset.spawn_y, -1);
            var creature = new AbstractCreature(lab.world, StaticWorld.GetCreatureTemplate("Slugcat"), null, location, new EntityID(-1, 0));
            var character = new SlugcatStats.Name(reset.character);
            if (!ModManager.NewSlugcatsModule) session.characterStats = new SlugcatStats(character, false);
            creature.state = new PlayerState(creature, 0, character, false);
            room.abstractRoom.AddEntity(creature);
            session.AddPlayer(creature);
            creature.RealizeInRoom();
            var cat = (Player)creature.realizedCreature;
            cat.controller = new Controller(this);
            lab.cameras[0].followAbstractCreature = creature;
            session.playersSpawned = true;
            for (int i = 0; i < reset.items.Length; i++)
            {
                AbstractPhysicalObject item = reset.items[i] == "spear"
                    ? (AbstractPhysicalObject)new AbstractSpear(lab.world, null, location, lab.GetNewID(), false)
                    : new AbstractPhysicalObject(lab.world, AbstractPhysicalObject.AbstractObjectType.Rock, null, location, lab.GetNewID());
                room.abstractRoom.AddEntity(item);
                item.RealizeInRoom();
                cat.SlugcatGrab(item.realizedObject, i);
            }
            if (metrics != null) metrics.spawn_ms = spawnTimer.Elapsed.TotalMilliseconds;
        }

        private void BeginStep(Request request)
        {
            RequireReady();
            if (Cat.dead) throw new InvalidOperationException("Player is dead. Reset before stepping.");
            if (!paused) throw new InvalidOperationException("Pause before issuing a synchronous step.");
            if (request.action == null || Math.Abs((long)request.action.x) > 1 || Math.Abs((long)request.action.y) > 1 ||
                request.ticks < 1 || request.ticks > MaxTicks)
                throw new ArgumentException("Invalid action or tick count (1–4096).");
            action = request.action;
            remaining = request.ticks;
            executed = unityFrames = drawCalls = renderFrames = 0;
            events.Clear();
            frames = request.trace ? new List<Observation>(remaining) : null;
            operation = Stopwatch.StartNew();
        }

        private void Loop(On.MainLoopProcess.orig_RawUpdate orig, MainLoopProcess process, float dt)
        {
            if (process != lab) { orig(process, dt); return; }
            try { Drive(dt); }
            catch (Exception e) { Fail(e); }
        }

        private void Drive(float dt)
        {
            frame++;
            if (transitioning)
            {
                if (awaitingConstruction) return;
                lab.Update();
                DrawGame();
                if (Cat?.room?.ReadyForPlayer == true && Cat.room.fullyLoaded)
                {
                    transitioning = false;
                    ready = true;
                    tick = 0;
                    lastRoom = Cat.room.abstractRoom.name;
                    lastShortcut = Cat.inShortcut;
                    var status = Status();
                    status.elapsed_ms = (float)operation.Elapsed.TotalMilliseconds;
                    status.room_load_ms = (float)loading.Elapsed.TotalMilliseconds;
                    if (metrics != null)
                    {
                        metrics.managed = GC.GetTotalMemory(false);
                        metrics.allocated = UnityEngine.Profiling.Profiler.GetTotalAllocatedMemoryLong();
                        metrics.collections = GC.CollectionCount(0);
                        metrics.rooms = lab.world.activeRooms.Count;
                        metrics.stage = Futile.stage.GetChildCount();
                        metrics.loading = lab.world.loadingRooms.Count;
                        metrics.unloading = lab.world.unloadingRooms.Count;
                        metrics.listeners = UpdateSignal == null ? -1 :
                            (UpdateSignal.GetValue(Futile.instance) as Delegate)?.GetInvocationList().Length ?? 0;
                        metrics.side = manager.sideProcesses.Count;
                        metrics.clock = lab.clock;
                        metrics.tracked = retired.Count;
                        foreach (var old in retired)
                        {
                            if (old.room.IsAlive) metrics.old_rooms++;
                            if (old.player.IsAlive) metrics.old_players++;
                        }
                        status.reset_metrics = metrics;
                        metrics = null;
                    }
                    ApplyMode();
                    Complete(status);
                }
                return;
            }

            bool stepping = remaining > 0;
            if (stepping)
            {
                unityFrames++;
                if (OnDemandRendering.willCurrentFrameRender) renderFrames++;
            }
            bool draw = mode == "debug" || (mode == "fast" && frame % 4 == 0);
            int budget = 0;
            if (ready && (stepping || !paused))
            {
                if (mode == "debug")
                {
                    accumulator += dt * lab.framesPerSecond;
                    budget = Math.Min((int)accumulator, 3);
                    accumulator = Math.Min(accumulator - budget, 1);
                }
                else budget = mode == "fast" ? 24 : 64;
            }
            for (int i = 0; i < budget && (!paused || remaining > 0); i++)
            {
                if (lab.GamePaused || lab.pauseUpdate || !lab.processActive)
                    throw new InvalidOperationException("Native game is paused or is switching processes.");
                var before = lab.clock;
                var profile = pending?.Profile == true ? pending : null;
                long started = profile == null ? 0 : Stopwatch.GetTimestamp();
                thrown = throwMode = null;
                lab.Update();
                if (profile != null) profile.Physics += Stopwatch.GetTimestamp() - started;
                if (unchecked(lab.clock - before) != 1)
                    throw new InvalidOperationException("Game clock did not advance exactly once.");
                tick++;
                var cat = Cat;
                string currentRoom = cat?.room?.abstractRoom.name ?? cat?.abstractCreature.Room?.name;
                bool inShortcut = cat?.inShortcut ?? false;
                string end = cat == null ? "player_missing" :
                    cat.dead ? "death" : lab.GetArenaGameSession.sessionEnded ? "session_ended" : null;
                Observation observation = null;
                if (stepping)
                {
                    executed++;
                    remaining--;
                    if (frames != null || remaining == 0 || end != null) observation = Observe();
                    frames?.Add(observation);
                    if (lastRoom != null && currentRoom != lastRoom) AddEvent("room_changed", currentRoom, lastRoom);
                    if (inShortcut != lastShortcut) AddEvent(inShortcut ? "shortcut_enter" : "shortcut_exit", currentRoom);
                    if (thrown != null) AddEvent("thrown", currentRoom, thrown);
                    if (end != null) AddEvent(end, currentRoom);
                }
                lastRoom = currentRoom;
                lastShortcut = inShortcut;
                if (end != null || (stepping && remaining == 0))
                {
                    if (end != null) paused = true;
                    if (stepping)
                    {
                        remaining = 0;
                        var status = Status(observe: false);
                        status.termination = end ?? "tick_limit";
                        status.actual_ticks = executed;
                        status.unity_frames = unityFrames;
                        status.elapsed_ms = (float)operation.Elapsed.TotalMilliseconds;
                        if (draw)
                        {
                            DrawGame();
                            draw = false;
                            drawCalls++;
                        }
                        status.render_calls = drawCalls;
                        status.render_frames = renderFrames;
                        status.frames = frames?.ToArray();
                        status.state = observation;
                        status.events = events.ToArray();
                        action = Neutral;
                        Complete(status);
                    }
                    break;
                }
            }
            if (draw)
            {
                DrawGame();
                if (stepping) drawCalls++;
            }
        }

        private void DrawGame()
        {
            // Draw-only effects can use Unity's shared RNG. Keep physics RNG on the tick timeline.
            var state = UnityEngine.Random.state;
            try { lab.GrafUpdate(1f); }
            finally { UnityEngine.Random.state = state; }
        }

        private void AddEvent(string type, string room, string value = null)
        {
            events.Add(new TickEvent { tick = tick, type = type, room = room, value = value });
        }

        private void Throw(On.Player.orig_ThrowObject orig, Player player, int grasp, bool eu)
        {
            var weapon = player == Cat ? player.grasps[grasp]?.grabbed as Weapon : null;
            orig(player, grasp, eu);
            if (weapon != null && weapon.mode == Weapon.Mode.Thrown)
            {
                thrown = weapon.abstractPhysicalObject.type.value;
                throwMode = weapon.mode.value;
            }
        }

        private Observation Observe()
        {
            var profile = pending?.Profile == true ? pending : null;
            long started = profile == null ? 0 : Stopwatch.GetTimestamp();
            var observation = BuildObservation();
            if (profile != null) profile.Observe += Stopwatch.GetTimestamp() - started;
            return observation;
        }

        private Observation BuildObservation()
        {
            Player cat = Cat;
            if (cat == null) return null;
            Room room = cat.room;
            string currentRoom = room?.abstractRoom.name ?? cat.abstractCreature.Room?.name;
            Control applied = new Control
            {
                x = cat.input[0].x, y = cat.input[0].y, jump = cat.input[0].jmp,
                grab = cat.input[0].pckp, throw_item = cat.input[0].thrw
            };
            return new Observation
            {
                tick = tick, game_clock = lab.clock, room = currentRoom, character = cat.SlugCatClass.value,
                body_mode = cat.bodyMode.value, animation = cat.animation.value, facing = cat.flipDirection,
                input = applied, requested = action, gravity = (room ?? lab.cameras[0].room).gravity,
                has_water = room?.water ?? false, water_level = room?.water == true ? room.FloatWaterLevel(cat.mainBodyChunk.pos) : 0,
                air_in_lungs = cat.airInLungs, lungs_exhausted = cat.lungsExhausted,
                head_submersion = cat.firstChunk.submersion,
                dead = cat.dead, stun = cat.stun, malnourished = cat.Malnourished,
                shortcut = cat.inShortcut, shortcut_enter = cat.inShortcut && !lastShortcut,
                shortcut_exit = !cat.inShortcut && lastShortcut, room_changed = lastRoom != null && lastRoom != currentRoom,
                can_jump = cat.canJump, can_wall_jump = cat.canWallJump, want_to_jump = cat.wantToJump,
                charge = cat.superLaunchJump, wall_slide = cat.wallSlideCounter, jump_boost = cat.jumpBoost,
                run_speed_factor = cat.slugcatStats.runspeedFac, pole_climb_factor = cat.slugcatStats.poleClimbSpeedFac,
                throwing_skill = cat.slugcatStats.throwingSkill,
                thrown = thrown, throw_mode = throwMode,
                chunks = Array.ConvertAll(cat.bodyChunks, c => new Chunk
                {
                    position = new Pair { x = c.pos.x, y = c.pos.y },
                    velocity = new Pair { x = c.vel.x, y = c.vel.y }, contact_x = c.ContactPoint.x, contact_y = c.ContactPoint.y
                }),
                held = Array.ConvertAll(cat.grasps, g => g?.grabbed?.abstractPhysicalObject.type.value ?? "")
            };
        }

        private static Terrain ReadTerrain(Room room)
        {
            var tiles = new StringBuilder(room.TileWidth * room.TileHeight);
            for (int y = 0; y < room.TileHeight; y++)
                for (int x = 0; x < room.TileWidth; x++)
                {
                    var tile = room.GetTile(x, y);
                    int code = (int)tile.Terrain | (tile.verticalBeam ? 8 : 0) | (tile.horizontalBeam ? 16 : 0) |
                        (tile.shortCut != 0 ? 32 : 0);
                    tiles.Append("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"[code]);
                }
            return new Terrain { width = room.TileWidth, height = room.TileHeight, tiles = tiles.ToString() };
        }

        private void Complete(Reply reply)
        {
            var call = pending;
            if (call != null)
            {
                if (call.Profile)
                {
                    call.Disconnects = transport.Disconnects;
                    if (call.Request?.op == "reset" && reply.ok && Cat?.room is Room room)
                    {
                        call.RoomObjects = room.updateList.Count;
                        call.AbstractEntities = room.abstractRoom.entities.Count;
                        call.ArenaPlayers = lab.Players.Count;
                    }
                }
                call.Encode = Stopwatch.GetTimestamp();
                var response = WireJson.Encode(reply);
                call.Encoded = Stopwatch.GetTimestamp();
                if (call.Profile) call.Collections = GC.CollectionCount(0) - call.Collections;
                call.Complete(response);
            }
            pending = null;
            operation = null;
            frames = null;
        }

        private void Fail(Exception error)
        {
            Logger.LogWarning(error);
            if (transitioning) ready = false;
            transitioning = false;
            paused = true;
            remaining = 0;
            action = Neutral;
            Complete(new Reply { ok = false, paused = true, ready = ready, game_version = version, mode = mode, error = error.Message });
        }
    }
}
