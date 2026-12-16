"""Local proposal review. Stores reviewed decisions separately from the agreement files."""
from __future__ import annotations

import json
import math
import re
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "work/december"
UI = Path(__file__).resolve().parent / "review_ui"
STAGES = ("sms_main", "cars_repeat", "cars_main_remaining")
ATTRS = {"occluded", "truncated", "group_of", "depiction", "inside"}

def prepare_tasks():
    tasks={}
    for s in STAGES:
        for t in json.loads((PACK/"prelabels"/f"{s}_predictions.json").read_text(encoding="utf-8")):
            key=t["data"]["id"]
            items=t["predictions"][0]["result"]
            choice={r["from_name"]:r["value"]["choices"][0] for r in items if r["type"]=="choices"}
            note=next((" ".join(r["value"]["text"]) for r in items if r["from_name"]=="comment"),"")
            d={"id":key,"stage":s,"priority":"uncertain" in choice,"reason":note}
            if s.startswith("sms"):
                d.update(text=t["data"]["text"],label=choice["label"],subtype=choice.get("subtype",""))
            else:
                region_attrs={v["id"]:v["value"]["choices"] for v in items if v["from_name"]=="attrs"}
                d.update(attribute_revision=t["predictions"][0]["model_version"],
                         boxes=[dict(x=v["value"]["x"]/100,y=v["value"]["y"]/100,w=v["value"]["width"]/100,
                                     h=v["value"]["height"]/100,score=v.get("score"),attrs=region_attrs.get(v["id"],[]))
                                for v in items if v["type"]=="rectanglelabels"])
            if key in tasks: raise ValueError(f"duplicate {key}")
            tasks[key]=d
    return tasks

def decision(task, payload):
    if not isinstance(payload,dict): raise ValueError("Ожидается объект")
    note=payload.get("note","")
    if not isinstance(note,str) or len(note)>500: raise ValueError("Комментарий максимум 500 знаков")
    out={"id":task["id"],"stage":task["stage"],"note":note.strip(),
         "provenance":"human_review_of_machine_proposal",
         "reviewed_at":datetime.now(timezone.utc).isoformat()}
    if task["stage"].startswith("sms"):
        label=payload.get("label"); subtype=payload.get("subtype","")
        if label not in ("ham","spam") or (label=="spam" and subtype not in ("smishing","fraud","prize","premium","promo")):
            raise ValueError("Укажите допустимую метку и подтип спама")
        out.update(label=label,subtype=subtype if label=="spam" else "")
    else:
        boxes=payload.get("boxes")
        if not isinstance(boxes,list) or len(boxes)>300: raise ValueError("Неверный список рамок")
        if not boxes and not note.strip(): raise ValueError("Для пустого кадра укажите причину")
        out["attribute_revision"]=task["attribute_revision"]
        out["boxes"]=[]
        for box in boxes:
            vals=[box[k] for k in ("x","y","w","h")]
            if not all(type(v) in (float,int) and math.isfinite(v) for v in vals):
                raise ValueError("Неверные координаты")
            x,y,w,h=vals
            if min(x,y)<0 or min(w,h)<=0 or x+w>1.00001 or y+h>1.00001:
                raise ValueError("Рамка должна целиком лежать в кадре")
            attrs=box.get("attrs",[])
            if not isinstance(attrs,list) or any(v not in ATTRS for v in attrs): raise ValueError("Неверный атрибут")
            out["boxes"].append(dict(x=x,y=y,w=w,h=h,attrs=sorted(set(attrs))))
        uncertain=payload.get("uncertain",False)
        if type(uncertain) is not bool: raise ValueError("Неверное значение uncertain")
        if uncertain and not out["note"]: raise ValueError("Опишите сомнение в комментарии")
        out["uncertain"]=uncertain
    return out

def serve(port):
    tasks=prepare_tasks()
    mapping={}
    import csv
    with (ROOT/"data/interim/car_enrichment/car_enrichment_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if re.fullmatch(r"car_new_\d{4}\.jpg",row["file_name"]):
                mapping[row["id"]]=row["file_name"]
    lock=Lock()
    token=secrets.token_urlsafe(24)
    save=PACK/"review"/"human_review_decisions.json"
    if save.is_file(): saved=json.loads(save.read_text(encoding="utf-8"))
    else: saved={}
    host=f"127.0.0.1:{port}"
    origin=f"http://{host}"
    class Handler(BaseHTTPRequestHandler):
        def answer(self,data,content,status=200):
            self.send_response(status)
            self.send_header("Content-Type",content)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers(); self.wfile.write(data)
        def js(self,obj,status=200):
            self.answer(json.dumps(obj,ensure_ascii=False).encode(),"application/json; charset=utf-8",status)
        def do_GET(self):
            if self.headers.get("Host")!=host: return self.send_error(403)
            route=urlsplit(self.path).path
            if route in ("/","/proposals.html","/proposals.js","/style.css","/review.html","/app.js"):
                name=route[1:] or "proposals.html"
                mime={".html":"text/html",".css":"text/css",".js":"text/javascript"}
                return self.answer((UI/name).read_bytes(),mime[Path(name).suffix]+"; charset=utf-8")
            if route=="/queue":
                with lock: return self.js({"token":token,"tasks":list(tasks.values()),"reviewed":saved})
            if route.startswith("/image/") and route[7:] in mapping:
                file=PACK/"images"/mapping[route[7:]]
                if file.is_file(): return self.answer(file.read_bytes(),"image/jpeg")
            self.send_error(404)
        def do_POST(self):
            if (self.path!="/decision" or self.headers.get("Host")!=host
                    or self.headers.get("Origin")!=origin or self.headers.get("X-Review-Token")!=token
                    or self.headers.get_content_type()!="application/json"):
                return self.send_error(403)
            try:
                size=int(self.headers.get("Content-Length",0))
                if not 1<=size<=200000: raise ValueError("Размер запроса")
                data=json.loads(self.rfile.read(size))
                item=tasks[data["id"]]; ok=decision(item,data)
                with lock:
                    nxt={**saved,item["id"]:ok}
                    tmp=save.with_suffix(".tmp")
                    tmp.write_text(json.dumps(nxt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
                    tmp.replace(save)
                    saved.update({item["id"]:ok})
                return self.js(ok)
            except (TypeError,KeyError,ValueError) as e:
                return self.js({"error":str(e)},400)
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        print(f"{origin}/proposals.html · {len(tasks)} задач",flush=True)
        server.serve_forever()

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8766)
    serve(parser.parse_args().port)
