import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def todo(msg="not implemented yet"):
    print("TODO:", msg)
    sys.exit(77)

def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
