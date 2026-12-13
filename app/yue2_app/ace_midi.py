"""Loss-aware projection of a frozen, single-voice MIDI melody into ABC."""
from fractions import Fraction


def pitch_abc(pitch):
    # Explicit naturals avoid inherited accidentals in the same measure.
    note = ("=C","^C","=D","^D","=E","=F","^F","=G","^G","=A","^A","=B")[pitch % 12]
    octave = pitch // 12 - 1
    return note.lower()+"'"*(octave-5) if octave>=5 else note+","*(4-octave)


def project(data):
    if not data.get("mapping_confirmed"):
        raise ValueError("请先确认旋律轨道用途")
    tracks=[t for t in data["tracks"] if t["role"]=="melody" and t["notes"]]
    if len(tracks)!=1 or len(data["tempos"])!=1 or len(data["meters"])!=1:
        raise ValueError("转换需要一条明确的旋律轨、固定速度和拍号。原稿可继续在 MIDI 编辑器中使用。")
    notes=sorted(tracks[0]["notes"],key=lambda n:n["tick"])
    ppq=data["ppq"]
    meter=data["meters"][0]
    n,d=meter["numerator"],meter["denominator"]
    bpm=60_000_000/data["tempos"][0]["tempo"]
    size=Fraction(16*n,d)
    if not 20<=bpm<=300 or d not in (2,4,8,16) or n>16 or size.denominator!=1:
        raise ValueError("当前速度或拍号不适合转换，请保留原 MIDI")
    bar=int(size)
    if (notes[-1]["tick"]+notes[-1]["duration"])/ppq*60/bpm>600 or len(notes)>4096:
        raise ValueError("请缩短旋律至 600 秒、4096 个音符内")
    tokens=[]
    cursor=0
    def emit(symbol,length):
        nonlocal cursor
        while length:
            step=min(length,bar-cursor%bar)
            length-=step
            cursor+=step
            tokens.append(symbol+(str(step) if step!=1 else "")+("-" if length and symbol!="z" else ""))
            if cursor%bar==0:
                tokens.append("|\n" if (cursor//bar)%4==0 else "|")
    for note in notes:
        tick=Fraction(note["tick"]*4,ppq)
        duration=Fraction(note["duration"]*4,ppq)
        if tick.denominator!=1 or duration.denominator!=1:
            raise ValueError("存在无法精确落在十六分网格的音符，请先在副本中校正节拍")
        if int(tick)<cursor:
            raise ValueError("旋律含重叠音符或和弦，请先分出单声部，原 MIDI 已保留")
        if not 24<=note["pitch"]<=108:
            raise ValueError("音高超出当前 ABC 转换范围，请先调整八度")
        emit("z",int(tick)-cursor)
        emit(pitch_abc(note["pitch"]),int(duration))
    padding=(-cursor)%bar
    emit("z",padding)
    header=f"X:1\nM:{n}/{d}\nL:1/16\nQ:1/4={round(bpm)}\nK:C\n"
    score=header+" ".join(tokens).strip()
    warnings=["只转换所选旋律，和弦、鼓组、力度、音色与控制事件保留在 MIDI 文档中。"]
    if abs(round(bpm)-bpm)>.001:
        warnings.append(f"谱面速度从 {bpm:.3f} 取整到 {round(bpm)} BPM。")
    if padding:
        warnings.append(f"末小节补入 {padding} 个十六分休止单位。")
    return {"score":score,"notes":len(notes),"warnings":warnings,"version":data["version"],"document_id":data["id"]}
