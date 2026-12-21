import type { Replay } from "../types";

export function StepDetails({
  replay,
  cursor,
}: {
  replay: Replay;
  cursor: number;
}) {
  const transition = cursor > 0 ? replay.transitions[cursor - 1] : null;
  return (
    <section className="step-details">
      <div className="pane-subtitle">
        Selected transition:{" "}
        {cursor === 0 ? "reset" : `${cursor - 1} → ${cursor}`}
      </div>
      {transition ? (
        <>
          <div className="detail-rows">
            {replay.agents.map((name, agent) => (
              <div className="detail-row" key={name}>
                <span className={`agent-chip agent-chip-${agent}`}>{name}</span>
                <span>
                  {replay.action_names[transition.actions[agent]] ??
                    transition.actions[agent]}
                </span>
                <span className={transition.events[agent] ? "event" : ""}>
                  {transition.events[agent] || "—"}
                </span>
              </div>
            ))}
          </div>
          <div className="step-footer">
            <span>
              Team reward: <strong>{transition.team_reward.toFixed(2)}</strong>
            </span>
            <span>
              {transition.terminated
                ? "Treasure reached"
                : transition.truncated
                  ? "Time limit"
                  : "In progress"}
            </span>
          </div>
        </>
      ) : (
        <div className="reset-note">
          Initial environment state. Select a step to inspect an action.
        </div>
      )}
    </section>
  );
}
