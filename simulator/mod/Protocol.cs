using System;
using System.IO;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;

#pragma warning disable CS0649 // Request fields are assigned by JSON deserialization.
namespace SlugReach
{
    [DataContract]
    public sealed class Control
    {
        [DataMember] public int x, y;
        [DataMember] public bool jump, grab, throw_item;
    }

    [DataContract]
    public sealed class Request
    {
        [DataMember] public int schema, ticks, seed, spawn_x, spawn_y;
        [DataMember] public bool custom_spawn, trace, profile, digital_axes;
        [DataMember] public string token, op, mode, room, character;
        [DataMember] public string[] items;
        [DataMember] public Control action;
    }

    [DataContract]
    public sealed class RoomConfig
    {
        [DataMember] public int schema, spawn_x, spawn_y;
        [DataMember] public float gravity = 1;
    }

    [DataContract]
    public struct Pair
    {
        [DataMember] public float x, y;
    }

    [DataContract]
    public sealed class Chunk
    {
        [DataMember] public Pair position, velocity;
        [DataMember] public int contact_x, contact_y;
    }

    [DataContract]
    public sealed class Observation
    {
        [DataMember] public int tick, game_clock, facing, can_jump, can_wall_jump, want_to_jump, charge, wall_slide, stun, throwing_skill;
        [DataMember] public string room, character, body_mode, animation, thrown, throw_mode;
        [DataMember] public bool dead, shortcut, shortcut_enter, shortcut_exit, room_changed, has_water, malnourished;
        [DataMember] public float gravity, jump_boost, water_level, run_speed_factor, pole_climb_factor;
        [DataMember] public float air_in_lungs, head_submersion;
        [DataMember] public bool lungs_exhausted;
        [DataMember] public Control input, requested;
        [DataMember] public Chunk[] chunks;
        [DataMember] public string[] held;
    }

    [DataContract]
    public sealed class Terrain
    {
        [DataMember] public int width, height;
        [DataMember] public string tiles;
    }

    [DataContract]
    public sealed class TickEvent
    {
        [DataMember] public int tick;
        [DataMember] public string type, room, value;
    }

    [DataContract]
    public sealed class ResetMetrics
    {
        [DataMember] public int stage, removed, loading, unloading, listeners;
        [DataMember] public int id, rooms, side, tracked, old_rooms, old_players, collections, clock;
        [DataMember] public long managed, allocated;
        [DataMember] public double shutdown_ms, clean_ms, construct_ms, spawn_ms;
    }

    [DataContract]
    public sealed class Reply
    {
        [DataMember] public int schema = 1, actual_ticks, render_calls, unity_frames, render_frames;
        [DataMember] public bool ok = true, ready, paused;
        [DataMember] public string error, game_version, mode, termination;
        [DataMember(EmitDefaultValue = false)] public bool digital_axes;
        [DataMember] public float elapsed_ms, room_load_ms;
        [DataMember(EmitDefaultValue = false)] public ResetMetrics reset_metrics;
        [DataMember] public Observation state;
        [DataMember] public Observation[] frames;
        [DataMember] public TickEvent[] events;
        [DataMember] public Terrain terrain;
    }
    internal static class WireJson
    {
        private static class Serializer<T>
        {
            internal static readonly DataContractJsonSerializer Instance = new DataContractJsonSerializer(
                typeof(T), new DataContractJsonSerializerSettings { MaxItemsInObjectGraph = 1_000_000 });
        }

        internal static T Decode<T>(string json)
        {
            using (var stream = new MemoryStream(Encoding.UTF8.GetBytes(json)))
                return (T)Serializer<T>.Instance.ReadObject(stream);
        }

        internal static string Encode<T>(T value)
        {
            using (var stream = new MemoryStream())
            {
                Serializer<T>.Instance.WriteObject(stream, value);
                return Encoding.UTF8.GetString(stream.GetBuffer(), 0, (int)stream.Length);
            }
        }
    }
}
