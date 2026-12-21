import { scaleLinear } from "d3-scale";
import type { Evidence, Replay } from "../types";

const colors = ["#5545ba", "#087d84", "#9a5e14", "#a73569", "#527b1e"];
const teamColor = "#a56518";
const width = 900;
const height = 220;
const margin = { left: 58, right: 18, top: 30, bottom: 32 };

function valuesAt(series: Evidence, t: number, channel: number): number[] {
  if (series.scope === "agent_time")
    return series.values[t].map((agent) => agent[channel]);
  return [series.values[t][channel]];
}

export function CreditTimeline({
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
  const steps = replay.transitions.length;
  const count = series.scope === "agent_time" ? replay.agents.length : 1;
  const values = Array.from({ length: steps }, (_, t) =>
    valuesAt(series, t, channel),
  );
  const flat = values.flat();
  const low = Math.min(0, ...flat);
  const high = Math.max(0, ...flat);
  const pad = Math.max((high - low) * 0.16, 0.04);
  const x = scaleLinear()
    .domain([0, steps])
    .range([margin.left, width - margin.right]);
  const y = scaleLinear()
    .domain([low - pad, high + pad])
    .range([height - margin.bottom, margin.top]);
  const ticks = y.ticks(5);
  const names = series.scope === "agent_time" ? replay.agents : ["Team"];
  const total = flat.reduce((sum, value) => sum + value, 0);
  const selected = cursor > 0 ? values[cursor - 1] : null;

  function seek(clientX: number, target: SVGSVGElement) {
    const bounds = target.getBoundingClientRect();
    const svgX = ((clientX - bounds.left) / bounds.width) * width;
    onCursor(Math.max(0, Math.min(steps, Math.round(x.invert(svgX)))));
  }

  return (
    <section className="window timeline">
      <div className="window-title">
        <span>Evidence over time — {series.name}</span>
        <span>
          {series.kind} · {series.units}
        </span>
      </div>
      <div className="legend">
        {names.map((name, agent) => (
          <span key={name}>
            <i
              style={{
                background:
                  series.scope === "agent_time"
                    ? colors[agent % colors.length]
                    : teamColor,
              }}
            />
            {name}
          </span>
        ))}
        <span className="event-legend">
          <i />
          Event
        </span>
      </div>
      <svg
        className="chart"
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${series.name} at each transition; use the slider below to inspect exact values`}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          seek(event.clientX, event.currentTarget);
        }}
        onPointerMove={(event) => {
          if (event.buttons) seek(event.clientX, event.currentTarget);
        }}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={margin.left}
              x2={width - margin.right}
              y1={y(tick)}
              y2={y(tick)}
              className={Math.abs(tick) < 1e-9 ? "zero-line" : "grid-line"}
            />
            <text
              x={margin.left - 10}
              y={y(tick) + 4}
              textAnchor="end"
              className="axis-label"
            >
              {tick.toFixed(2)}
            </text>
          </g>
        ))}
        {Array.from({ length: count }, (_, agent) => {
          const points = values
            .map((row, t) => `${x(t + 1)},${y(row[agent])}`)
            .join(" ");
          return (
            <polyline
              key={agent}
              points={points}
              fill="none"
              stroke={
                series.scope === "agent_time"
                  ? colors[agent % colors.length]
                  : teamColor
              }
              strokeWidth="2.8"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          );
        })}
        {replay.transitions.map(
          (transition, t) =>
            transition.events.some(Boolean) && (
              <circle
                key={t}
                cx={x(t + 1)}
                cy={margin.top - 12}
                r="3.4"
                fill={teamColor}
              >
                <title>{`Step ${t + 1}: ${transition.events.filter(Boolean).join(", ")}`}</title>
              </circle>
            ),
        )}
        <line
          x1={x(cursor)}
          x2={x(cursor)}
          y1={margin.top - 18}
          y2={height - margin.bottom}
          className="cursor-line"
        />
        {selected?.map((value, agent) => (
          <circle
            key={agent}
            cx={x(cursor)}
            cy={y(value)}
            r="5"
            fill={
              series.scope === "agent_time"
                ? colors[agent % colors.length]
                : teamColor
            }
            stroke="#141c2f"
            strokeWidth="2"
          />
        ))}
        <text x={margin.left} y={height - 6} className="axis-label">
          RESET
        </text>
        <text
          x={width - margin.right}
          y={height - 6}
          textAnchor="end"
          className="axis-label"
        >
          STEP {steps}
        </text>
      </svg>
      <div className="timeline-values">
        <span>{cursor === 0 ? "No transition yet" : `Step ${cursor}`}</span>
        {selected?.map((value, agent) => (
          <strong
            key={agent}
            style={{
              color:
                series.scope === "agent_time"
                  ? colors[agent % colors.length]
                  : teamColor,
            }}
          >
            {names[agent]} {value.toFixed(4)}
          </strong>
        ))}
        <span className="sum-check">
          Sum {total.toFixed(4)}
          {series.expected_sum !== null && series.channels.length === 1
            ? ` · target ${series.expected_sum.toFixed(4)} · difference ${(total - series.expected_sum).toFixed(4)}`
            : ""}
        </span>
      </div>
    </section>
  );
}
