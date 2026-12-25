import os
TIMEOUT = None if os.name == 'nt' else 5
import re
from math_verify import parse,verify

def boxed(text):
    pos = text.rfind(r"\boxed{")
    if pos < 0:
        return None
    start = pos + len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def adjudicate(solution,output):
    """Strict V6 correctness. Parser failures have no confirmed wrong answer."""
    gold,pred=boxed(solution),boxed(output)
    if not gold or not gold.strip():raise ValueError('Missing reference box')
    if not pred or not pred.strip():return gold,pred,False,False
    if re.sub(r"\s+","",gold)==re.sub(r"\s+","",pred):
        return gold,pred,True,True
    try:
        g=parse("$"+gold+"$",parsing_timeout=TIMEOUT)
        p=parse("$"+pred+"$",parsing_timeout=TIMEOUT)
        if not g or not p:return gold,pred,False,False
        ok=bool(verify(g,p,timeout_seconds=TIMEOUT))
        # math-verify may return only its raw text fallback on parse failure.
        valid=all(any(not isinstance(obj,str) for obj in items) for items in (g,p))
        return gold,pred,ok,ok or valid
    except Exception:
        return gold,pred,False,False

def score(solution,output):
    return adjudicate(solution,output)[:3]
