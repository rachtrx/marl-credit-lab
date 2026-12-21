import type { EpisodeIndex, Replay } from "../types";

export function EpisodePane({
  items,
  selectedId,
  replay,
  onSelect,
}: {
  items: EpisodeIndex[];
  selectedId: string;
  replay: Replay;
  onSelect: (id: string) => void;
}) {
  return (
    <aside className="window episode-pane">
      <div className="window-title">
        Episodes <span>{items.length}</span>
      </div>
      <div className="episode-list">
        {items.map((item) => (
          <button
            type="button"
            key={item.id}
            className={`episode-row ${selectedId === item.id ? "active" : ""}`}
            onClick={() => onSelect(item.id)}
          >
            <span className="episode-icon">{item.team_return ? "✓" : "×"}</span>
            <span className="episode-name">
              {item.method} · {item.team_return ? "success" : "failure"}
            </span>
            <span className="episode-steps">{item.steps}</span>
          </button>
        ))}
      </div>
      <div className="pane-subtitle">Run details</div>
      <div className="run-fields">
        <div>
          <span>Policy</span>
          <strong>{String(replay.provenance.policy_source ?? "—")}</strong>
        </div>
        <div>
          <span>Train seed</span>
          <strong>{String(replay.provenance.training_seed ?? "—")}</strong>
        </div>
        <div>
          <span>Eval seed</span>
          <strong>{String(replay.provenance.evaluation_seed ?? "—")}</strong>
        </div>
        <div>
          <span>Bootstrap</span>
          <strong>
            {String(replay.provenance.bootstrap_expert_steps ?? "—")}
          </strong>
        </div>
        <div>
          <span>Return</span>
          <strong>{replay.team_return.toFixed(1)}</strong>
        </div>
      </div>
    </aside>
  );
}
