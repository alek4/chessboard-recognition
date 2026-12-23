"""A minimal UCI engine for tests: it answers every 'go' with a fixed score
that grows with the Skill Level it was given."""
import sys

skill = 0
for line in sys.stdin:
    cmd = line.split()
    if not cmd:
        continue
    if cmd[0] == "uci":
        print("id name fake\noption name Skill Level type spin default 20 min 0 max 20\n"
              "option name Threads type spin default 1 min 1 max 8\n"
              "option name Hash type spin default 16 min 1 max 1024\nuciok", flush=True)
    elif cmd[0] == "isready":
        print("readyok", flush=True)
    elif cmd[0] == "setoption" and "Skill" in cmd:
        skill = int(cmd[-1])
    elif cmd[0] == "go":
        print(f"info depth 1 score cp {skill * 10} pv e2e4", flush=True)
        import time; time.sleep(0.05)
        print("bestmove e2e4", flush=True)
    elif cmd[0] == "quit":
        break
