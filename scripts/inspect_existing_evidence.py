"""Inspect existing output only: no model, source download or production calls."""
import base64, json, math, os, re, shutil, subprocess, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from PIL import Image, ImageDraw, ImageFont
root=Path("payload").resolve()
out=Path("review-output"); out.mkdir(exist_ok=True)
for archive in list(root.rglob("*.zip"))[:4]:
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        if len(entries)>1500 or sum(i.file_size for i in entries)>1_000_000_000:
            raise RuntimeError("Unexpected archive size")
        dest=root/"unpacked"/archive.stem
        for item in entries:
            p=PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts or ((item.external_attr>>16)&0o170000)==0o120000:
                raise RuntimeError("Unsafe archive path")
            target=dest.joinpath(*p.parts)
            if not target.resolve().is_relative_to(root): raise RuntimeError("Unsafe destination")
            if item.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as src,target.open("wb") as dst: shutil.copyfileobj(src,dst)
import tarfile
archives=list(root.rglob("*.tgz"))+list(root.rglob("*.tar.gz"))
for archive in archives[:4]:
    with tarfile.open(archive,"r:*") as tar:
        entries=tar.getmembers()
        if len(entries)>2000 or sum(i.size for i in entries)>1_000_000_000:
            raise RuntimeError("Unexpected checkpoint archive size")
        dest=root/"unpacked"/archive.name.replace(".tar.gz","").replace(".tgz","")
        for item in entries:
            p=PurePosixPath(item.name)
            if p.is_absolute() or ".." in p.parts or not (item.isfile() or item.isdir()):
                raise RuntimeError("Unsafe checkpoint archive member")
            target=dest.joinpath(*p.parts)
            if not target.resolve().is_relative_to(root):
                raise RuntimeError("Unsafe checkpoint destination")
            if item.isdir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(item) as src,target.open("wb") as dst:
                    shutil.copyfileobj(src,dst)

files=sorted(p for p in root.rglob("*") if p.is_file())
print("REVIEW_FILE_LIST "+json.dumps([{"path":str(p.relative_to(root)),"bytes":p.stat().st_size} for p in files][:400]),flush=True)
def scrub(v):
    if isinstance(v,dict):
        return {k:("[redacted]" if re.search(r"(?:secret|cookie|authorization|api.?key|access.?token|credential|password)",k,re.I) else scrub(x)) for k,x in v.items()}
    if isinstance(v,list): return [scrub(x) for x in v]
    if isinstance(v,str):
        v=re.sub(r"(?i)([?&](?:key|token|api_key|access_token)=)[^&\s]+",r"\1[redacted]",v)
        return re.sub(r"AIza[A-Za-z0-9_-]{20,}","[redacted]",v)
    return v
budget=1_800_000
for p in files:
    if p.suffix.lower()==".json":
        try:
            clean=scrub(json.loads(p.read_text()))
            text=json.dumps(clean,ensure_ascii=True,separators=(",",":"))
            if len(text)<=260000 and len(text)<=budget:
                print("REVIEW_JSON "+json.dumps({"path":str(p.relative_to(root)),"data":clean},ensure_ascii=True),flush=True)
                budget-=len(text)
            else:
                print("REVIEW_LARGE_JSON "+json.dumps({"path":str(p.relative_to(root)),"bytes":len(text),"keys":list(clean)[:50] if isinstance(clean,dict) else "list"}),flush=True)
        except (ValueError,UnicodeError,OSError): print("REVIEW_UNREADABLE_JSON "+str(p.relative_to(root)),flush=True)
    elif p.suffix.lower() in {".srt",".vtt"} or (p.suffix.lower() in {".txt",".md"} and any(w in p.name.lower() for w in ("script","description","chapter","title"))):
        try: print("REVIEW_TEXT "+json.dumps({"path":str(p.relative_to(root)),"text":scrub(p.read_text()[:50000])},ensure_ascii=True),flush=True)
        except (UnicodeError,OSError): pass

case=os.environ.get("AUDIT_CASE","unknown")
print("REVIEW_CASE "+json.dumps({"case":case}),flush=True)
for p in files:
    if p.suffix.lower()==".jsonl" and "gemini-usage" in p.name:
        rows=[]
        for line in p.read_text(errors="replace").splitlines()[:500]:
            try: rows.append(scrub(json.loads(line)))
            except ValueError: pass
        print("REVIEW_JSON "+json.dumps({"path":str(p.relative_to(root)),"data":{"records":rows}},ensure_ascii=True),flush=True)
    if p.name=="production.log":
        tail=[line for line in p.read_text(errors="replace").splitlines()[-150:]
              if not re.search(r"\b(?:API_KEY|COOKIES|Authorization|GITHUB_TOKEN)\b",line,re.I)]
        print("REVIEW_TEXT "+json.dumps({"path":str(p.relative_to(root)),"text":scrub("\n".join(tail)[-10000:])}),flush=True)
font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font=ImageFont.truetype(font_path,15) if Path(font_path).exists() else ImageFont.load_default()
thumbs=sorted(p for p in files if re.fullmatch(r"thumbnail-\d+\.jpe?g",p.name,re.I))
if thumbs:
    from PIL import ImageOps
    selected=thumbs[:10]; w,h=400,225; cell_h=250; cols=3
    sheet=Image.new("RGB",(cols*w,math.ceil(len(selected)/cols)*cell_h),(20,20,24))
    draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(selected):
        x=(i%cols)*w;y=(i//cols)*cell_h
        with Image.open(p) as im:
            im=ImageOps.contain(im.convert("RGB"),(w,h),Image.Resampling.LANCZOS)
            sheet.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
        draw.text((x+8,y+h+4),p.name,font=font,fill="white")
    dest=out/"thumbnails.jpg";sheet.save(dest,quality=87,optimize=True)
    print("REVIEW_IMAGE "+json.dumps({"name":"thumbnails","case":case,"mime":"image/jpeg","base64":base64.b64encode(dest.read_bytes()).decode()}),flush=True)
videos=[p for p in files if p.name=="final-video.mp4"]
if not videos:
    print("REVIEW_NO_FINISHED_EXPORT "+case,flush=True)
    raise SystemExit(0)
video=videos[0]
probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_format","-show_streams","-of","json",str(video)]))
print("REVIEW_PROBE "+json.dumps(scrub(probe)),flush=True)
duration=float(probe["format"]["duration"])
plan=json.loads(os.environ.get("AUDIT_SAMPLE_PLAN","{}"))
intro_end=min(float(plan.get("intro_end",20)),duration,60)
intro_times=[float(t) for t in range(0,max(1,int(math.ceil(intro_end))),2)][:30]
rank_times=[]
for chapter in plan.get("chapters",[]):
    if not str(chapter.get("title","")).startswith("#"):continue
    for delta in (1,4,7,10):
        t=float(chapter["start"])+delta
        if t<duration:rank_times.append((t,str(chapter["title"])))
def contact(name,entries):
    if not entries:return
    folder=out/name;folder.mkdir(exist_ok=True)
    def extract(item):
        i,(t,label)=item;dest=folder/f"{i:03}.jpg"
        subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1","-ss",f"{t:.6f}","-i",str(video),
                        "-frames:v","1","-vf","scale=320:180","-q:v","3","-y",str(dest)],
                       check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        return dest
    with ThreadPoolExecutor(max_workers=2) as pool:paths=list(pool.map(extract,enumerate(entries)))
    cols=4;sheet=Image.new("RGB",(cols*320,math.ceil(len(paths)/cols)*210),(20,20,24));draw=ImageDraw.Draw(sheet)
    for i,(p,(t,label)) in enumerate(zip(paths,entries)):
        x=(i%cols)*320;y=(i//cols)*210
        with Image.open(p) as im:sheet.paste(im.convert("RGB"),(x,y))
        draw.text((x+4,y+184),f"{t:.1f}s {label}"[:43],font=font,fill="white")
    dest=out/(name+".jpg");sheet.save(dest,quality=85,optimize=True)
    print("REVIEW_IMAGE "+json.dumps({"name":name,"case":case,"mime":"image/jpeg","base64":base64.b64encode(dest.read_bytes()).decode()}),flush=True)
contact("main-intro",[(t,"opening") for t in intro_times])
contact("rank-entries",rank_times[:32])
print("REVIEW_EXTRACTION_COMPLETE",flush=True)
