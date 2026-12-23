"""A minimal UCI engine for tests: it answers every 'go' with a fixed score
per depth (10 centipawns each) for the side to move, up to the depth asked."""
import sys

for line in sys.stdin:
    cmd = line.split()
    if not cmd:
        continue
    if cmd[0] == "uci":
        print("id name fake\n"
              "option name Threads type spin default 1 min 1 max 8\n"
              "option name Hash type spin default 16 min 1 max 1024\nuciok", flush=True)
    elif cmd[0] == "isready":
        print("readyok", flush=True)
    elif cmd[0] == "go":
        depth = int(cmd[cmd.index("depth") + 1])
        for d in range(1, depth + 1):
            print(f"info depth {d} score cp {d * 10} pv e2e4", flush=True)
            # a bound is not a score: it must be ignored
            print(f"info depth {d} score cp 9999 lowerbound pv e2e4", flush=True)
        print("bestmove e2e4", flush=True)
    elif cmd[0] == "quit":
        break
