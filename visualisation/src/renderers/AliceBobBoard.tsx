import type { Frame } from "../types";

const doors = new Map(["4,2", "4,6"].map((point, index) => [point, index]));
const keys = new Map(["3,5", "5,1"].map((point, index) => [point, index]));

export function AliceBobBoard({ frame }: { frame: Frame }) {
  const width = frame.grid.length;
  const height = frame.grid[0].length;
  const cells = [];
  for (let y = height - 1; y >= 0; y--) {
    for (let x = 0; x < width; x++) {
      const point = `${x},${y}`;
      const door = doors.get(point);
      const key = keys.get(point);
      const agent = frame.positions.findIndex(
        (position) => position[0] === x && position[1] === y,
      );
      const closedDoor = door !== undefined && frame.keys_active[door];
      const openDoor = door !== undefined && !frame.keys_active[door];
      const activeKey = key !== undefined && frame.keys_active[key];
      const treasure = x === 7 && y === 7;
      const wall = frame.grid[x][y] === 1 && door === undefined;
      const tile = wall ? "wall" : closedDoor ? "door" : "floor";
      const label = [
        `(${x}, ${y})`,
        wall && "wall",
        closedDoor && `door ${door} closed`,
        openDoor && `door ${door} open`,
        activeKey && `key ${key}`,
        treasure && "treasure",
        agent >= 0 && (agent === 0 ? "Alice" : "Bob"),
      ]
        .filter(Boolean)
        .join(", ");
      cells.push(
        <div
          key={point}
          className={`tile ${tile}`}
          title={label}
          aria-label={label}
        >
          {openDoor && (
            <span className="door-open" aria-hidden="true">
              ⌁
            </span>
          )}
          {activeKey && (
            <span className={`key key-${key}`} aria-hidden="true">
              ◆
            </span>
          )}
          {treasure && (
            <span className="treasure" aria-hidden="true">
              ✦
            </span>
          )}
          {agent >= 0 && (
            <span className={`agent agent-${agent}`} aria-hidden="true">
              {agent === 0 ? "A" : "B"}
            </span>
          )}
        </div>,
      );
    }
  }
  return (
    <div
      className="board"
      role="img"
      aria-label="Alice and Bob 9 by 9 environment grid"
      style={{
        gridTemplateColumns: `repeat(${width}, minmax(0, 1fr))`,
        gridTemplateRows: `repeat(${height}, minmax(0, 1fr))`,
      }}
    >
      {cells}
    </div>
  );
}
