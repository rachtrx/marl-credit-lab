import type { EpisodeIndex, Replay } from "../types";

export function Toolbar({
  items,
  selectedId,
  replay,
  seriesIndex,
  channel,
  cursor,
  playing,
  onEpisode,
  onSeries,
  onChannel,
  onCursor,
  onPlay,
}: {
  items: EpisodeIndex[];
  selectedId: string;
  replay: Replay;
  seriesIndex: number;
  channel: number;
  cursor: number;
  playing: boolean;
  onEpisode: (id: string) => void;
  onSeries: (index: number) => void;
  onChannel: (index: number) => void;
  onCursor: (value: number) => void;
  onPlay: () => void;
}) {
  const steps = replay.transitions.length;
  const series = replay.evidence[seriesIndex];
  return (
    <div className="command-strip">
      <div className="command-group">
        <button type="button" title="Reset" onClick={() => onCursor(0)}>
          ⟲
        </button>
        <button
          type="button"
          title="Previous state"
          onClick={() => onCursor(cursor - 1)}
          disabled={cursor === 0}
        >
          ◀
        </button>
        <button
          type="button"
          title={playing ? "Pause" : "Play"}
          onClick={onPlay}
        >
          {playing ? "Ⅱ" : "▶"}
        </button>
        <button
          type="button"
          title="Next state"
          onClick={() => onCursor(cursor + 1)}
          disabled={cursor === steps}
        >
          ▶|
        </button>
      </div>
      <label>
        Episode{" "}
        <select
          value={selectedId}
          onChange={(event) => onEpisode(event.target.value)}
        >
          {items.map((item) => (
            <option value={item.id} key={item.id}>
              {item.title}
            </option>
          ))}
        </select>
      </label>
      <label>
        Evidence{" "}
        <select
          value={seriesIndex}
          onChange={(event) => onSeries(Number(event.target.value))}
        >
          {replay.evidence.map((item, index) => (
            <option value={index} key={index}>
              {item.name} · {item.scope === "team_time" ? "team" : "agents"}
            </option>
          ))}
        </select>
      </label>
      {series.channels.length > 1 && (
        <label>
          Value{" "}
          <select
            value={channel}
            onChange={(event) => onChannel(Number(event.target.value))}
          >
            {series.channels.map((name, index) => (
              <option value={index} key={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
      )}
      <input
        type="range"
        min="0"
        max={steps}
        step="1"
        value={cursor}
        onChange={(event) => onCursor(Number(event.target.value))}
        aria-label="Episode state"
      />
      <span className="step-readout">
        {cursor} / {steps}
      </span>
    </div>
  );
}
