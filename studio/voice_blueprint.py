"""5-Dimension Acoustic Blueprint for Qwen3-TTS-1.7B-VoiceDesign.

Tuned for Modern Urban TV-Drama / Natural Conversational Realism:
- ZERO announcer/radio-drama/stage triggers ("播音腔", "电台", "广播剧", "朗诵", "夸张").
- ZERO direct speech-rate directives ("语速", "偏快", "偏慢", "急促", "缓慢", "轻快").
- Expands concise character descriptions into structured natural acoustic prompts
  (Identity/Age, Pitch Register, Vocal Texture, Articulation/Tone, Conversational Baseline).
"""
from __future__ import annotations

import re

FEMALE_HINTS = (
    "女", "姐", "妹", "姨", "妈", "母", "娘", "姑", "婆", "千金", "御姐", "少女", "萝莉",
    "妻", "太太", "夫人", "嫂", "小姐", "女士", "妇", "丫头", "女孩", "女生", "姑娘", "导购",
    "闺蜜", "媳妇", "护士", "空姐",
)
MALE_HINTS = (
    "男", "哥", "弟", "爸", "父", "爷", "叔", "伯", "舅", "公", "老爷", "老头", "壮汉", "汉子",
    "少年", "小伙", "大叔", "大哥", "师傅", "先生", "老公", "丈夫",
    "警察", "警员", "警官", "保安", "队长", "门卫", "交警", "局长",
    "老汉", "大爷", "大伯", "小弟", "胖哥", "服务生",
)
STRICT_FEMALE_NAME_MARKERS = (
    "舅妈", "伯母", "叔母", "师母", "大妈", "姑妈", "姨妈", "表姐", "表妹",
    "小秘书女", "店长女", "女童", "老太太", "奶奶", "外婆", "母亲",
    "母", "妈", "女", "姐", "妹", "姨", "姑", "婆", "娘", "妻",
    "太太", "夫人", "小姐", "女士", "嫂", "丫头", "姑娘", "闺蜜",
    "媳妇", "护士", "空姐", "少女", "萝莉", "学妹",
)
STRICT_MALE_NAME_MARKERS = (
    "男", "父", "爸", "哥", "弟", "爷", "叔", "伯", "舅",
    "老公", "丈夫", "老头", "壮汉", "汉子", "小伙", "大叔", "大哥",
    "先生", "少年", "大爷", "老汉", "小弟", "公子", "少爷", "欧巴",
)
ELDER_HINTS = ("老年", "老人", "奶奶", "爷爷", "外婆", "外公", "老太太", "老头", "老爷子", "花甲", "六十", "七十", "55", "60", "65")
MIDDLE_HINTS = ("中年", "母亲", "父亲", "父", "母", "妈", "爸", "姨", "大姐", "叔", "伯", "舅妈", "局长", "大叔", "阿姨", "四十", "五十", "40", "45", "50", "38", "36")
YOUNG_HINTS = ("少年", "少女", "萝莉", "女童", "童声", "小姑娘", "丫头", "学妹", "学生", "小伙", "青年", "年轻", "千金", "二十", "廿", "小涂坤", "小北北", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28")
REGISTER_HINTS = ("音区", "高音", "中高音", "中低音", "低音区", "低沉", "清亮", "清脆", "脆甜", "沙哑", "烟嗓", "洪亮")
STYLE_HINTS = ("吐字", "咬字", "口吻", "气息", "尾音", "共鸣", "质感", "语气")


def infer_strict_name_gender(name: str) -> str:
    """Inspect ONLY the character's own name for unmistakable gender markers."""
    n = (name or "").strip()
    if not n:
        return "unknown"
    if any(k in n for k in STRICT_FEMALE_NAME_MARKERS):
        return "female"
    if any(k in n for k in STRICT_MALE_NAME_MARKERS):
        return "male"
    return "unknown"


def infer_age_group(name: str, raw_desc: str = "", age_group: str = "") -> str:
    """Infer 'elder', 'middle', 'young', or 'adult' from description, name, and fallback age_group."""
    desc = raw_desc or ""
    n = name or ""
    m_num = re.search(r"(\d{1,2})\s*岁", desc)
    if m_num:
        age = int(m_num.group(1))
        if age >= 55:
            return "elder"
        if 38 <= age <= 54:
            return "middle"
        if age <= 27:
            return "young"
        return "adult"
    if re.search(r"(六|七|八)十", desc):
        return "elder"
    if re.search(r"(四|五)十", desc):
        return "middle"
    if re.search(r"(二十|十几|四五岁)", desc):
        return "young"
    if re.search(r"三十", desc):
        return "adult"

    combo = f"{n} {desc}"
    if any(k in combo for k in ("老头", "老爷子", "老太太", "奶奶", "爷爷", "外婆", "外公", "老年", "老人", "花甲", "七十", "六十")):
        return "elder"
    if any(k in combo for k in ("中年", "母亲", "父亲", "妈", "爸", "姨", "大姐", "叔", "伯", "舅妈", "局长", "大叔", "阿姨", "五十", "四十")):
        return "middle"
    if any(k in combo for k in ("少女", "少年", "萝莉", "女童", "童声", "小姑娘", "丫头", "学妹", "学生", "小伙", "青年", "年轻", "千金", "二十", "小涂坤", "小北北")):
        return "young"
    ag = (age_group or "").strip().lower()
    if ag in ("elder", "middle", "young", "adult"):
        return ag
    return "adult"


def infer_gender_hint(name: str, raw_desc: str = "") -> str:
    """Infer 'female', 'male', or 'unknown' from character name and voice description."""
    desc = raw_desc or ""
    if any(k in desc for k in ("女性", "女声", "少女", "御姐", "千金")):
        return "female"
    if any(k in desc for k in ("男性", "男声", "少年", "大叔", "大哥")):
        return "male"
    n = name or ""
    if any(k in n for k in FEMALE_HINTS):
        return "female"
    if any(k in n for k in MALE_HINTS):
        return "male"
    combo = f"{n} {desc}"
    if any(k in combo for k in FEMALE_HINTS):
        return "female"
    if any(k in combo for k in MALE_HINTS):
        return "male"
    return "unknown"


def is_female_voice(name: str, gender: str = "", raw_desc: str = "") -> bool:
    g = (gender or "").strip().lower()
    if g in ("female", "f", "女"):
        return True
    if g in ("male", "m", "男"):
        return False
    desc = raw_desc or ""
    if any(k in desc for k in ("女性", "女声")):
        return True
    if any(k in desc for k in ("男性", "男声")):
        return False
    combo = f"{name} {desc}"
    return any(k in combo for k in FEMALE_HINTS)


def _infer_age_phrase(age_group: str, raw_desc: str, female: bool) -> str:
    m = re.search(
        r"(\d{2}\s*岁|二十[出几一二三四五六七八九]?岁|三十[出几一二三四五六七八九]?岁|四十[出几一二三四五六七八九]?岁|五十[出几一二三四五六七八九]?岁)",
        raw_desc,
    )
    if m:
        return m.group(1)
    ag = (age_group or "").strip().lower()
    if ag == "elder" or any(k in raw_desc for k in ELDER_HINTS):
        return "60岁左右"
    if ag == "middle" or any(k in raw_desc for k in MIDDLE_HINTS):
        return "45岁左右"
    if ag == "young" or any(k in raw_desc for k in YOUNG_HINTS):
        return "24岁左右" if female else "25岁左右"
    return "29岁左右" if female else "32岁左右"


def _strip_broadcast_words(text: str) -> str:
    t = text or ""
    for w in ("播音员", "播音腔", "播音", "广播剧", "电台主持", "电台", "朗诵腔", "朗诵", "舞台剧", "夸张"):
        t = t.replace(w, "")
    return re.sub(r"\s+", " ", t).strip("，。；、 ")


def _strip_pace_words(text: str) -> str:
    """Strip direct speech-rate directives so VoiceDesign keeps natural conversational cadence."""
    t = text or ""
    t = t.replace("急促干练", "干练")
    t = re.sub(r"语速[^\s，。；、（）()：:]*", "", t)
    t = re.sub(r"节奏(?:偏快|偏慢|明快|干脆|缓慢|舒缓|紧凑|急促)", "", t)
    for w in (
        "语速", "偏快", "偏慢", "偏缓", "偏急促", "微缓", "急促", "缓慢",
        "加快", "放慢", "慢悠悠", "飞快", "不紧不慢",
        "轻快活泼", "轻快口语化", "轻快随性", "轻快自然", "轻快",
    ):
        t = t.replace(w, "")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[（(]\s*[，、；。]*\s*[）)]", "", t)
    t = re.sub(r"[，、；]{2,}", "，", t)
    t = re.sub(r"([（(])[，、；\s]+", r"\1", t)
    t = re.sub(r"[，、；\s]+([）)。！？])", r"\1", t)
    t = re.sub(r"。[，、；\s]+", "。", t)
    t = re.sub(r"：{1}[，、；\s]+", "：", t)
    t = re.sub(r"：{1}([。）)])", r"\1", t)
    return t.strip("，。；、 ")


def build_voicedesign_prompt(name: str, gender: str, age_group: str, raw_desc: str) -> str:
    """Build a natural, zero-announcer, zero-pace-word VoiceDesign prompt."""
    desc = _strip_pace_words(_strip_broadcast_words(raw_desc))
    female = is_female_voice(name, gender, desc)
    has_reg = any(k in desc for k in REGISTER_HINTS)
    has_style = any(k in desc for k in STYLE_HINTS)

    if name == "旁白":
        if len(desc) >= 12:
            if not any(k in desc for k in ("拒绝播音", "不端腔", "不朗诵")):
                return f"{desc}。不拿腔不刻意加重音，彻底拒绝播音腔、电台主持感和朗诵腔。"
            return desc
        return (
            "一位34岁左右沉静平淡的现代都市男性，中低音区干净稳重、语调平直克制、情绪起伏很少，"
            "气息平顺、吐字自然，像安静客观地讲一段日常故事，不拿腔不刻意加重音，彻底拒绝播音腔、电台主持感和朗诵腔。"
        )

    if len(desc) >= 48 and has_reg and has_style:
        if "电视剧" not in desc and "自然松弛" not in desc:
            return f"{desc}。像现代都市电视剧同期生活原声对白一样自然松弛，口语化真实克制，不端腔不朗诵。"
        return desc

    age_str = _infer_age_phrase(age_group, desc, female)
    role_word = "女性" if female else "男性"

    if female:
        if any(k in desc for k in ("御姐", "强势", "泼辣", "高傲", "霸气", "女强", "总裁")):
            reg, tex, style, vibe = "中音区", "清晰干净有质感", "吐字清晰利落、口吻干脆", "自信飒爽但不歇斯底里，像真人职场对话"
        elif any(k in desc for k in ("娇", "甜", "千金", "萝莉", "少女", "活泼", "俏皮", "元气")):
            reg, tex, style, vibe = "中高音区", "清甜明亮、自然圆润", "吐字圆润自然、尾音微扬", "鲜活灵动带一点小任性和笑意"
        elif any(k in desc for k in ("温柔", "柔和", "治愈", "软糯", "文静", "害羞", "柔弱")):
            reg, tex, style, vibe = "中音区", "细腻柔润、带自然轻气声", "气息轻柔、口吻随和自然", "温和真诚像私下轻声聊天"
        elif any(k in desc for k in ("知性", "优雅", "干练", "面试官", "经理", "成熟", "冷")):
            reg, tex, style, vibe = "中低音区", "干净醇顺、生活化大方", "吐字清楚、口吻克制大方", "冷静自然有气质、不拿腔拿调"
        elif any(k in desc for k in ("中年", "母", "妈", "姨", "大姐", "慈祥", "虚弱")):
            reg, tex, style, vibe = "中音区", "带真实生活质感", "吐字自然舒展、很接地气", "像家里长辈日常说话一样真挚自然"
        else:
            reg, tex, style, vibe = "中高音区", "明亮干净、自然耐听", "吐字清晰、口吻口语化", "松弛自然、有生活气息"
    else:
        if any(k in desc for k in ("胖", "粗", "豪爽", "大哥", "混混", "老大", "威慑", "匪")):
            reg, tex, style, vibe = "中低音区", "带一点真实烟嗓沙哑质感", "吐字爽利、口吻直率", "说话直来直去、有生活江湖气"
        elif any(k in desc for k in ("少年", "阳光", "小伙", "清朗", "年轻", "俊朗", "痞", "浪")):
            reg, tex, style, vibe = "中偏高音区", "清朗干净、自然松弛", "吐字干净随性、带口语弹性", "像年轻朋友平时聊天一样轻松鲜活"
        elif any(k in desc for k in ("儒雅", "书卷", "温和", "父亲", "医生", "学者", "优雅")):
            reg, tex, style, vibe = "中音区", "温润随和、带一点生活暖意", "吐字温润平和、口吻内敛", "内敛真诚、温和实在"
        elif any(k in desc for k in ("冷冽", "阴沉", "高管", "老板", "经理", "算计", "精英")):
            reg, tex, style, vibe = "中低音区", "干净偏冷静、不刻意压嗓", "吐字干脆、口吻冷静克制", "冷静克制但真实接地气"
        elif any(k in desc for k in ("老", "中年", "叔", "老爷", "沧桑", "烟嗓", "沙哑")):
            reg, tex, style, vibe = "中低音区", "微带烟嗓和生活阅历感", "吐字稳重随意、带生活质感", "随性实在、毫无端腔"
        else:
            reg, tex, style, vibe = "中音区", "干净自然、辨识度高", "吐字清晰、口吻口语化", "真实松弛、像日常对话"

    core_trait = f"角色特点：{desc}。" if desc else ""
    return (
        f"一位{age_str}的中文{role_word}声音，{reg}，音质{tex}。"
        f"{style}，情绪基线{vibe}。{core_trait}"
        f"像现代都市电视剧同期生活原声对白一样自然松弛，口语化真实克制，不端腔不朗诵。"
    )


def pick_audition_text(name: str, gender: str = "", voice_desc: str = "") -> str:
    """Pick a relaxed, everyday conversational audition line (zero stagey drama)."""
    if name == "旁白":
        return "雨下得不算大，韩谦坐在路边啃完半个面包，顺手点开手机看了眼时间，心里其实早就有打算了。"
    desc = voice_desc or ""
    combo = f"{name} {desc}"
    if is_female_voice(name, gender, desc):
        if any(k in combo for k in ("病", "虚弱")):
            return "谦啊，你在外头好好照顾自己，别老省着吃，妈这边真的没事，听见没有？"
        if any(k in combo for k in ("大姐", "泼辣", "高亢", "雷厉", "嗓门")):
            return "哎呀你这孩子怎么这么倔呢，有事直接跟姐说就行，别一个人闷着呀。"
        if any(k in combo for k in ("中年", "母", "妈", "姨", "慈祥", "温和")):
            return "哎呀，这事儿可不能马虎，你出门在外多加小心，有什么难处千万别硬扛着。"
        if any(k in combo for k in ("御姐", "强势", "霸气", "冷艳", "高管", "主管", "老板")):
            return "行了，别绕弯子了。方案放这儿就行，能办就赶紧推进，办不了咱们再商量。"
        if any(k in combo for k in ("娇", "千金", "傲娇", "脆", "明艳")):
            return "哟，这才几天没见，还学会嘴硬了？行吧，待会儿可别反过来找我帮忙啊。"
        if any(k in combo for k in ("软糯", "萝莉", "三无", "少女", "甜")):
            return "哎，你怎么才来呀，我都等好一会儿了，再晚点好吃的都要没啦。"
        return "你确定要这么做吗？话我先说在前头，回头真弄麻烦了别怪我没提醒你。"

    if any(k in combo for k in ("混混", "豪爽", "粗犷", "胖", "大哥", "威慑", "匪")):
        return "行啊，小子胆子倒不小。那今天这事儿咱们就当面聊清楚，别绕圈子了。"
    if any(k in combo for k in ("老", "沙哑", "烟嗓", "老爷", "沧桑")):
        return "年轻时候我也一样急脾气，可这事急不来的，沉住气慢慢来就行。"
    if any(k in combo for k in ("中年", "父亲", "爸爸", "温润", "经理", "领导", "衙门")):
        return "这事儿牵扯不小，大家先别急着下结论，把实际情况捋清楚再定吧。"
    if any(k in combo for k in ("痞", "浪", "阳光", "少年", "小伙", "清朗", "俊朗")):
        return "哟，这事儿还有点意思。行吧，既然都这么说了，那咱们就按规矩来呗。"
    return "别慌，先把情况慢慢说清楚，总能找到合适的办法解决的。"


def mutate_prompt_for_separation(base_prompt: str, gender: str, attempt_idx: int) -> str:
    """Shift acoustic register/texture naturally when CAMPPlus flags a voiceprint collision."""
    if attempt_idx <= 0:
        return base_prompt
    female = (gender or "").lower() in ("female", "f", "女")
    if female:
        shifts = [
            " 【音色区分强化】：请换一个更轻盈自然的日常说话音高与口吻，咬字松弛灵动，像现实里另一个年轻女生在聊天。",
            " 【音色区分强化】：请略微调整音区高低与咬字松弛度，带一点独特的轻沙或清亮质感，保持生活化真实对白。",
        ]
    else:
        shifts = [
            " 【音色区分强化】：请换成更年轻清亮一点的日常中音区，减少刻意低沉共鸣，口吻轻松自然，像普通朋友聊天。",
            " 【音色区分强化】：请换一种有辨识度的真实嗓音质感（略带烟嗓或清瘦干练中音），语调自然随性，不要端着说话。",
        ]
    return base_prompt + shifts[min(attempt_idx - 1, len(shifts) - 1)]
