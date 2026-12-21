import { useEffect, useRef } from "react";
import type { Evidence, Replay } from "../types";

export function TransitionTable({
  replay,
  series,
  channel,
  cursor,
  onCursor,
}: {
  replay: Replay;
  series: Evidence;
  channel: number;
  cursor: number;
  onCursor: (value: number) => void;
}) {
  const scrollArea = useRef<HTMLDivElement>(null);
  const selectedRow = useRef<HTMLTableRowElement>(null);
  useEffect(() => {
    const area = scrollArea.current;
    const row = selectedRow.current;
    if (!area || !row) return;
    const pane = area.getBoundingClientRect();
    const item = row.getBoundingClientRect();
    const headerHeight = 42;
    if (item.top < pane.top + headerHeight)
      area.scrollTop -= pane.top + headerHeight - item.top;
    else if (item.bottom > pane.bottom)
      area.scrollTop += item.bottom - pane.bottom;
  }, [cursor]);
  return (
    <div className="table-scroll" ref={scrollArea}>
      <table className="step-table">
        <thead>
          <tr>
            <th>#</th>
            {replay.agents.map((agent) => (
              <th colSpan={3} key={agent}>
                {agent}
              </th>
            ))}
            <th colSpan={series.scope === "team_time" ? 2 : 1}>
              Reward / credit
            </th>
          </tr>
          <tr>
            <th>State</th>
            {replay.agents.map((agent) => [
              <th key={`${agent}-act`}>Action</th>,
              <th key={`${agent}-event`}>Event</th>,
              <th key={`${agent}-value`}>Value</th>,
            ])}
            <th>Reward</th>
            {series.scope === "team_time" && <th>Credit</th>}
          </tr>
        </thead>
        <tbody>
          {replay.transitions.map((transition, t) => (
            <tr
              key={t}
              ref={cursor === t + 1 ? selectedRow : undefined}
              className={cursor === t + 1 ? "selected" : ""}
              onClick={() => onCursor(t + 1)}
            >
              <td>{t + 1}</td>
              {replay.agents.map((agent, a) => [
                <td key={`${agent}-act`}>
                  {replay.action_names[transition.actions[a]] ??
                    transition.actions[a]}
                </td>,
                <td
                  key={`${agent}-event`}
                  className={transition.events[a] ? "event" : ""}
                >
                  {transition.events[a] || "·"}
                </td>,
                <td key={`${agent}-value`} className="num">
                  {series.scope === "agent_time"
                    ? series.values[t][a][channel].toFixed(4)
                    : "—"}
                </td>,
              ])}
              <td className="num">{transition.team_reward.toFixed(2)}</td>
              {series.scope === "team_time" && (
                <td className="num">{series.values[t][channel].toFixed(4)}</td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
