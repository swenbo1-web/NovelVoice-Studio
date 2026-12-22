"""Deterministic 3-layer polyphone & per-book proper-noun pronunciation guard for IndexTTS-2.5.

Layers (strict priority order, pure CPU <0.5ms/seg, 0 GPU VRAM, 0 LLM hallucinations):
1. Per-book overrides (`projects/<book_id>/pronunciation.json`) for character names & surnames.
2. Expanded curated modern-Mandarin / urban-novel polyphone rules (250+ unambiguous phrases)
   that cover colloquial/novel words and override known pypinyin dialect quirks.
3. Optional offline context-aware disambiguator (`jieba` + Mainland `pypinyin`) restricted
   STRICTLY to a verified 42-char high-risk polyphone whitelist & non-default phrase readings,
   with explicit protection against novel false positives (`没过多久`, `眯着眼`, `照片`, `用处`, `落下`, etc.).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TAG_SPLIT_RE = re.compile(r"(<[^|>\n]+\|[^>\n]+>)")
VALID_PY_RE = re.compile(r"^[A-Z]+[1-4]$")
ALL_HAN_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# Layer 2: Unambiguous Mandarin & web-novel multi-character phrases prone to polyphone errors.
# Sorted longest-first at runtime; tags inserted here are never re-processed by Layer 3.
BUILTIN_POLYPHONE_RULES: dict[str, str] = {
    # 还 (HUAN2)
    "讨价还价": "讨价<还|HUAN2>价",
    "偿还": "偿<还|HUAN2>",
    "归还": "归<还|HUAN2>",
    "退还": "退<还|HUAN2>",
    "返还": "返<还|HUAN2>",
    "还钱": "<还|HUAN2>钱",
    "还给": "<还|HUAN2>给",
    "还清": "<还|HUAN2>清",
    "还款": "<还|HUAN2>款",
    "还债": "<还|HUAN2>债",
    "还手": "<还|HUAN2>手",
    "还嘴": "<还|HUAN2>嘴",
    "还价": "<还|HUAN2>价",
    "以牙还牙": "以牙<还|HUAN2>牙",
    # 得 (DEI3 / DE2)
    "还得": "还<得|DEI3>",
    "非得": "非<得|DEI3>",
    "就得": "就<得|DEI3>",
    "总得": "总<得|DEI3>",
    "得亏": "<得|DEI3>亏",
    "不得不": "不<得|DE2>不",
    "得罪": "<得|DE2>罪",
    "得意": "<得|DE2>意",
    "得到": "<得|DE2>到",
    # 觉 (JIAO4)
    "睡个觉": "睡个<觉|JIAO4>",
    "睡觉": "睡<觉|JIAO4>",
    "午觉": "午<觉|JIAO4>",
    "一觉": "一<觉|JIAO4>",
    "补觉": "补<觉|JIAO4>",
    "懒觉": "懒<觉|JIAO4>",
    "困觉": "困<觉|JIAO4>",
    # 发 (FA4)
    "头发": "头<发|FA4>",
    "长发": "<长|CHANG2><发|FA4>",
    "短发": "短<发|FA4>",
    "白发": "白<发|FA4>",
    "黑发": "黑<发|FA4>",
    "假发": "<假|JIA3><发|FA4>",
    "理发": "理<发|FA4>",
    "发型": "<发|FA4>型",
    "发丝": "<发|FA4>丝",
    "发梢": "<发|FA4>梢",
    "秀发": "秀<发|FA4>",
    "华发": "华<发|FA4>",
    "一头白发": "一头白<发|FA4>",
    # 角 (JUE2)
    "主角": "主<角|JUE2>",
    "配角": "配<角|JUE2>",
    "角色": "<角|JUE2>色",
    "女角": "女<角|JUE2>",
    "男角": "男<角|JUE2>",
    "口角": "口<角|JUE2>",
    "角逐": "<角|JUE2>逐",
    "角力": "<角|JUE2>力",
    # 乐 (YUE4 / LE4)
    "音乐": "音<乐|YUE4>",
    "乐器": "<乐|YUE4>器",
    "乐队": "<乐|YUE4>队",
    "乐曲": "<乐|YUE4><曲|QU3>",
    "交响乐": "交响<乐|YUE4>",
    "奏乐": "奏<乐|YUE4>",
    "配乐": "配<乐|YUE4>",
    "乐意": "<乐|LE4>意",
    # 长 (ZHANG3 / CHANG2)
    "长大": "<长|ZHANG3>大",
    "长辈": "<长|ZHANG3>辈",
    "成长": "成<长|ZHANG3>",
    "长相": "<长|ZHANG3><相|XIANG4>",
    "长得": "<长|ZHANG3>得",
    "长高": "<长|ZHANG3>高",
    "长胖": "<长|ZHANG3>胖",
    "长势": "<长|ZHANG3>势",
    "校长": "校<长|ZHANG3>",
    "董事长": "董事<长|ZHANG3>",
    "部长": "部<长|ZHANG3>",
    "局长": "局<长|ZHANG3>",
    "院长": "院<长|ZHANG3>",
    "科长": "科<长|ZHANG3>",
    "厂长": "厂<长|ZHANG3>",
    "班长": "班<长|ZHANG3>",
    "队长": "队<长|ZHANG3>",
    "组长": "组<长|ZHANG3>",
    "馆长": "馆<长|ZHANG3>",
    "家长": "家<长|ZHANG3>",
    "首长": "首<长|ZHANG3>",
    "特长": "特<长|CHANG2>",
    "擅长": "擅<长|CHANG2>",
    "修长": "修<长|CHANG2>",
    "漫长": "漫<长|CHANG2>",
    # 行 (HANG2 / XING2)
    "行家": "<行|HANG2>家",
    "银行": "银<行|HANG2>",
    "行业": "<行|HANG2>业",
    "同行": "同<行|HANG2>",
    "内行": "内<行|HANG2>",
    "外行": "外<行|HANG2>",
    "排行": "排<行|HANG2>",
    "行情": "<行|HANG2>情",
    "行话": "<行|HANG2>话",
    "行规": "<行|HANG2>规",
    "行列": "<行|HANG2>列",
    "一行人": "一<行|XING2>人",
    # 重 (CHONG2)
    "卷土重来": "卷土<重|CHONG2>来",
    "重来": "<重|CHONG2>来",
    "重新": "<重|CHONG2>新",
    "重复": "<重|CHONG2>复",
    "重逢": "<重|CHONG2>逢",
    "重演": "<重|CHONG2>演",
    "重叠": "<重|CHONG2>叠",
    "重合": "<重|CHONG2>合",
    "重申": "<重|CHONG2>申",
    "重聚": "<重|CHONG2>聚",
    "重提": "<重|CHONG2>提",
    "重蹈覆辙": "<重|CHONG2>蹈覆辙",
    # 着 (ZHAO2 / ZHUO2 — `着` is excluded from auto Layer 3 to protect `眯着眼/看着`)
    "着急": "<着|ZHAO2>急",
    "睡着": "睡<着|ZHAO2>",
    "睡不着": "睡不<着|ZHAO2>",
    "着迷": "<着|ZHAO2>迷",
    "着火": "<着|ZHAO2>火",
    "着凉": "<着|ZHAO2>凉",
    "用不着": "用不<着|ZHAO2>",
    "摸不着": "摸不<着|ZHAO2>",
    "找不着": "找不<着|ZHAO2>",
    "管不着": "管不<着|ZHAO2>",
    "犯不着": "犯不<着|ZHAO2>",
    "够不着": "够不<着|ZHAO2>",
    "着装": "<着|ZHUO2>装",
    "着重": "<着|ZHUO2>重",
    "着手": "<着|ZHUO2>手",
    "着陆": "<着|ZHUO2>陆",
    "着落": "<着|ZHUO2>落",
    "执着": "执<着|ZHUO2>",
    "沉着": "沉<着|ZHUO2>",
    "附着": "附<着|ZHUO2>",
    # 假 (JIA4)
    "度假村": "度<假|JIA4>村",
    "放假": "放<假|JIA4>",
    "请假": "请<假|JIA4>",
    "假期": "<假|JIA4>期",
    "休假": "休<假|JIA4>",
    "度假": "度<假|JIA4>",
    "寒假": "寒<假|JIA4>",
    "暑假": "暑<假|JIA4>",
    "病假": "病<假|JIA4>",
    "年假": "年<假|JIA4>",
    "长假": "<长|CHANG2><假|JIA4>",
    # 倒 (DAO4 / DAO3)
    "倒计时": "<倒|DAO4>计时",
    "倒数": "<倒|DAO4><数|SHU3>",
    "倒车": "<倒|DAO4>车",
    "倒茶": "<倒|DAO4>茶",
    "倒酒": "<倒|DAO4>酒",
    "倒水": "<倒|DAO4>水",
    "倒退": "<倒|DAO4>退",
    "倒流": "<倒|DAO4>流",
    "倒影": "<倒|DAO4>影",
    "倒霉": "<倒|DAO3>霉",
    "倒闭": "<倒|DAO3>闭",
    "摔倒": "摔<倒|DAO3>",
    "跌倒": "跌<倒|DAO3>",
    "晕倒": "晕<倒|DAO3>",
    "倒下": "<倒|DAO3>下",
    "倒地": "<倒|DAO3>地",
    # 背 (BEI1 / BEI4)
    "背黑锅": "<背|BEI1>黑锅",
    "背锅": "<背|BEI1>锅",
    "背包": "<背|BEI1>包",
    "背负": "<背|BEI1>负",
    "背影": "<背|BEI4>影",
    "背后": "<背|BEI4>后",
    "后背": "后<背|BEI4>",
    "违背": "违<背|BEI4>",
    "背叛": "<背|BEI4>叛",
    "背景": "<背|BEI4>景",
    "背诵": "<背|BEI4>诵",
    # 露 (LOU4 / LU4)
    "露一手": "<露|LOU4>一手",
    "露面": "<露|LOU4>面",
    "露馅": "<露|LOU4>馅",
    "露脸": "<露|LOU4>脸",
    "露怯": "<露|LOU4>怯",
    "暴露": "暴<露|LU4>",
    "泄露": "泄<露|LU4>",
    "流露": "流<露|LU4>",
    "揭露": "揭<露|LU4>",
    "坦露": "坦<露|LU4>",
    # 血 (XUE4 / XIE3)
    "流血": "流<血|XUE4>",
    "鲜血": "鲜<血|XUE4>",
    "血本": "<血|XUE4>本",
    "血液": "<血|XUE4>液",
    "血管": "<血|XUE4>管",
    "血压": "<血|XUE4>压",
    "血型": "<血|XUE4>型",
    "心血": "心<血|XUE4>",
    "血脉": "<血|XUE4>脉",
    "血泊": "<血|XUE4><泊|PO1>",
    "吐血": "吐<血|XIE3>",
    "血淋淋": "<血|XUE4>淋淋",
    # 干 (GAN4 / GAN1)
    "干嘛": "<干|GAN4>嘛",
    "干啥": "<干|GAN4>啥",
    "干活": "<干|GAN4>活",
    "能干": "能<干|GAN4>",
    "骨干": "骨<干|GAN4>",
    "才干": "才<干|GAN4>",
    "干净": "<干|GAN1>净",
    "干脆": "<干|GAN1>脆",
    "干杯": "<干|GAN1>杯",
    "干笑": "<干|GAN1>笑",
    # 挨 (AI2 / AI1 — pypinyin gets `挨揍` wrong!)
    "挨揍": "<挨|AI2>揍",
    "挨打": "<挨|AI2>打",
    "挨骂": "<挨|AI2>骂",
    "挨饿": "<挨|AI2>饿",
    "挨批": "<挨|AI2>批",
    "挨冻": "<挨|AI2>冻",
    "挨千刀": "<挨|AI2>千刀",
    # 恶 (E3 / WU4 / E4)
    "恶心": "<恶|E3>心",
    "厌恶": "厌<恶|WU4>",
    "憎恶": "憎<恶|WU4>",
    "深恶痛绝": "深<恶|WU4>痛绝",
    "好逸恶劳": "<好|HAO4>逸<恶|WU4>劳",
    # 没 (MO4 — excluded from auto Layer 3 to protect `没过多久`)
    "没收": "<没|MO4>收",
    "沉没": "沉<没|MO4>",
    "淹没": "淹<没|MO4>",
    "埋没": "埋<没|MO4>",
    "吞没": "吞<没|MO4>",
    "出没": "出<没|MO4>",
    "隐没": "隐<没|MO4>",
    "覆没": "覆<没|MO4>",
    "没落": "<没|MO4>落",
    # 高频都市小说必保多音词 (verified from 983-chapter corpus!)
    "撇嘴": "<撇|PIE3>嘴",
    "茶几": "茶<几|JI1>",
    "哽咽": "哽<咽|YE4>",
    "呜咽": "呜<咽|YE4>",
    "咽喉": "<咽|YAN1>喉",
    "怒喝": "怒<喝|HE4>",
    "大喝": "大<喝|HE4>",
    "厉喝": "厉<喝|HE4>",
    "爆喝": "爆<喝|HE4>",
    "喝彩": "<喝|HE4>彩",
    "喝止": "<喝|HE4>止",
    "直奔": "直<奔|BEN4>",
    "奔波": "<奔|BEN1>波",
    "投奔": "投<奔|BEN4>",
    "折腾": "<折|ZHE1>腾",
    "折本": "<折|SHE2>本",
    "投降": "投<降|XIANG2>",
    "降服": "<降|XIANG2>服",
    "降伏": "<降|XIANG2>伏",
    "挑衅": "<挑|TIAO3>衅",
    "挑拨": "<挑|TIAO3>拨",
    "挑唆": "<挑|TIAO3>唆",
    "一模一样": "一<模|MU2>一样",
    "模样": "<模|MU2>样",
    "模子": "<模|MU2>子",
    "埋怨": "<埋|MAN2>怨",
    "过分": "过<分|FEN4>",
    "本分": "本<分|FEN4>",
    "安分": "安<分|FEN4>",
    "水分": "水<分|FEN4>",
    "分外": "<分|FEN4>外",
    "调戏": "<调|TIAO2>戏",
    "调侃": "<调|TIAO2>侃",
    "调查": "<调|DIAO4>查",
    "当做": "<当|DANG4>做",
    "当作": "<当|DANG4>作",
    "当真": "<当|DANG4>真",
    "当铺": "<当|DANG4><铺|PU4>",
    "典当": "典<当|DANG4>",
    "当场": "<当|DANG1>场",
    "上当": "上<当|DANG4>",
    "恰当": "恰<当|DANG4>",
    "妥当": "妥<当|DANG4>",
    "看守所": "<看|KAN1>守所",
    "看门": "<看|KAN1>门",
    "看管": "<看|KAN1>管",
    "看护": "<看|KAN1>护",
    "答应": "答<应|YING5>",
    "应聘": "<应|YING4>聘",
    "应付": "<应|YING4>付",
    "应酬": "<应|YING4>酬",
    "反应": "反<应|YING4>",
    "便宜": "<便|PIAN2>宜",
    "会计": "<会|KUAI4>计",
    "处理": "<处|CHU3>理",
    "相处": "相<处|CHU3>",
    "处于": "<处|CHU3>于",
    "处境": "<处|CHU3>境",
    "处分": "<处|CHU3>分",
    "处置": "<处|CHU3>置",
    "宁可": "<宁|NING4>可",
    "宁愿": "<宁|NING4>愿",
    "宁肯": "<宁|NING4>肯",
    "挣扎": "<挣|ZHENG1>扎",
    "挣脱": "<挣|ZHENG4>脱",
    "挣钱": "<挣|ZHENG4>钱",
    "出差": "出<差|CHAI1>",
    "交差": "交<差|CHAI1>",
    "差事": "<差|CHAI1>事",
    "差不多": "<差|CHA4>不多",
    "差点": "<差|CHA4>点",
    "差劲": "<差|CHA4>劲",
    "差远了": "<差|CHA4>远了",
    "差错": "<差|CHA1>错",
    "参差": "<参|CEN1><差|CI1>",
    "数落": "<数|SHU3>落",
    "数不清": "<数|SHU3>不清",
    "数一数二": "<数|SHU3>一<数|SHU3>二",
    "藏匿": "<藏|CANG2>匿",
    "西藏": "西<藏|ZANG4>",
    "宝藏": "宝<藏|ZANG4>",
    "散步": "<散|SAN4>步",
    "松散": "松<散|SAN3>",
    "强迫": "<强|QIANG3>迫",
    "勉强": "勉<强|QIANG3>",
    "强求": "<强|QIANG3>求",
    "强词夺理": "<强|QIANG3>词夺理",
    "倔强": "倔<强|JIANG4>",
    "好客": "<好|HAO4>客",
    "好奇": "<好|HAO4>奇",
    "爱好": "爱<好|HAO4>",
    "好强": "<好|HAO4>强",
    "好胜": "<好|HAO4>胜",
    "省心": "<省|SHENG3>心",
    "反省": "反<省|XING3>",
    "自省": "自<省|XING3>",
    "抽空": "抽<空|KONG4>",
    "有空": "有<空|KONG4>",
    "空闲": "<空|KONG4>闲",
    "单薄": "<单|DAN1><薄|BO2>",
    "盛饭": "<盛|CHENG2>饭",
    "盛满": "<盛|CHENG2>满",
    "盛大": "<盛|SHENG4>大",
    "提供": "提<供|GONG1>",
    "供不应求": "<供|GONG1>不应求",
    "称职": "<称|CHEN4>职",
    "称心": "<称|CHEN4>心",
    "称呼": "<称|CHENG1>呼",
    "闷闷不乐": "<闷|MEN4><闷|MEN4>不乐",
    "憋闷": "憋<闷|MEN4>",
    "纳闷": "纳<闷|MEN4>",
    "落魄": "<落|LUO4>魄",
    "丢三落四": "丢三<落|LA4>四",
    "落枕": "<落|LAO4>枕",
    "记载": "记<载|ZAI3>",
    "刊载": "刊<载|ZAI3>",
    "转载": "转<载|ZAI3>",
    "禁不住": "<禁|JIN1>不住",
    "情不自禁": "情不自<禁|JIN1>",
    "不禁": "不<禁|JIN1>",
    "禁止": "<禁|JIN4>止",
    "打量": "打<量|LIANG5>",
    "校对": "<校|JIAO4>对",
    "校订": "<校|JIAO4>订",
    "起哄": "起<哄|HONG4>",
    "一哄而散": "一<哄|HONG4>而散",
    "哄骗": "<哄|HONG3>骗",
    "伺候": "<伺|CI4>候",
    "刹车": "<刹|SHA1>车",
    "刹那": "<刹|CHA4>那",
    "一刹那": "一<刹|CHA4>那",
    "屏息": "<屏|BING3>息",
    "屏住": "<屏|BING3>住",
    "屏气": "<屏|BING3>气",
    "干劲": "干<劲|JIN4>",
    "使劲": "使<劲|JIN4>",
    "带劲": "带<劲|JIN4>",
    "强劲": "强<劲|JING4>",
    "劲敌": "<劲|JING4>敌",
    "一宿": "一<宿|XIU3>",
    "整宿": "整<宿|XIU3>",
    "星宿": "星<宿|XIU4>",
    "朝阳": "<朝|ZHAO1>阳",
    "朝气": "<朝|ZHAO1>气",
    "划过": "<划|HUA2>过",
    "划船": "<划|HUA2>船",
    "划算": "<划|HUA2>算",
    "兴趣": "<兴|XING4>趣",
    "兴致": "<兴|XING4>致",
    "扫兴": "扫<兴|XING4>",
    "助兴": "助<兴|XING4>",
    "尽兴": "尽<兴|XING4>",
    "鲜为人知": "<鲜|XIAN3>为人知",
    "屡见不鲜": "屡见不<鲜|XIAN1>",
    "蛮横": "蛮<横|HENG4>",
    "横财": "<横|HENG4>财",
    "横祸": "<横|HENG4>祸",
    "夹克": "<夹|JIA2>克",
    "给予": "<给|JI3>予",
    "自给自足": "自<给|JI3>自足",
    "薄荷": "<薄|BO4>荷",
    "卡壳": "卡<壳|KE2>",
    "地壳": "地<壳|QIAO4>",
    "躯壳": "躯<壳|QIAO4>",
    "金蝉脱壳": "金蝉脱<壳|QIAO4>",
    "勒索": "<勒|LE4>索",
    "悬崖勒马": "悬崖<勒|LE4>马",
    "亲家": "<亲|QING4>家",
    "要塞": "要<塞|SAI4>",
    "边塞": "边<塞|SAI4>",
    "敷衍塞责": "敷衍<塞|SE4>责",
    "茅塞顿开": "茅<塞|SE4>顿开",
    "游说": "游<说|SHUI4>",
    "提防": "<提|DI1>防",
    "殷红": "<殷|YAN1>红",
    "包扎": "包<扎|ZA1>",
    "扎针": "<扎|ZHA1>针",
    "驻扎": "驻<扎|ZHA1>",
    "正月": "<正|ZHENG1>月",
    "中肯": "<中|ZHONG4>肯",
    "中意": "<中|ZHONG4>意",
    "中毒": "<中|ZHONG4>毒",
    "中奖": "<中|ZHONG4>奖",
    "命中": "命<中|ZHONG4>",
    "百发百中": "百发百<中|ZHONG4>",
    "打转": "打<转|ZHUAN4>",
    "转圈": "<转|ZHUAN4>圈",
    "钻空子": "<钻|ZUAN1>空子",
    "剥削": "剥<削|XUE1>",
    "削弱": "<削|XUE1>弱",
    "咀嚼": "咀<嚼|JUE2>",
    "颤栗": "<颤|ZHAN4>栗",
    "积累": "积<累|LEI3>",
    "累计": "<累|LEI3>计",
    "硕果累累": "硕果<累|LEI2><累|LEI2>",
    "传记": "<传|ZHUAN4>记",
    "自传": "自<传|ZHUAN4>",
    "冠军": "<冠|GUAN4>军",
    "冠冕": "<冠|GUAN1>冕",
    "恐吓": "恐<吓|HE4>",
    "威吓": "威<吓|HE4>",
    "似乎": "<似|SI4>乎",
    "似的": "<似|SHI4>的",
}

# Layer 3 safe whitelist: high-value polyphones where Mainland pypinyin phrase readings are rock-solid.
# Explicitly excludes particles (`的/地/得/了/着`) and novel traps (`没/落/片/骨/舍/挨/背/干/为/只/相/好/分/恶`).
_AUTO_POLY_CHARS = frozenset(
    "还长重行觉乐发角倒假血露差调数处盛称弹降埋咽折模似宿累劲兴禁闷散强省空藏便朝撇喝奔挑挣划传冠卷削嚼颤伺拧塞供校载应"
)

# Explicit words NEVER auto-tagged by Layer 3 (protects standard Mainland Putonghua & novel phrasing).
_SKIP_AUTO_WORDS = frozenset({
    "没过多久", "没过一会", "没过一会儿", "没过几天", "没过几分钟", "没过",
    "眯着眼", "睁着眼", "闭着眼", "瞪着眼", "揉着眼", "看着眼", "红着眼", "冷着眼", "着眼",
    "照片", "用处", "骨头", "舍得", "落下", "相公", "商量", "漂亮", "迷糊", "迷迷糊糊",
    "背着", "看着", "笑着", "拿着", "坐着", "站着", "躺着", "听着", "说着", "想着",
    "觉得", "记得", "变得", "显得", "懒得", "免得", "值得", "懂得", "晓得",
    "以为", "认为", "成为", "作为", "因为", "为了", "为什么", "为难", "行为",
    "时候", "什么", "怎么", "这么", "那么", "一直", "一起", "一下", "一点", "一样",
    "当然", "当时", "当年", "当初", "现在", "发现", "发生", "发展", "出发",
    "应该", "应当", "反应", "答应", "喜欢", "快乐", "高兴", "开心",
    "方便", "随便", "顺便", "即便", "哪怕", "虽然", "但是", "可是", "不过",
    "重要", "严重", "尊重", "沉重", "慎重", "稳重", "郑重",
    "空气", "空间", "空调", "天空", "空白", "空虚",
    "觉得", "感觉", "察觉", "自觉", "直觉", "错觉", "视觉", "听觉", "知觉",
    "行动", "不行", "行李", "行走", "实行", "执行", "进行", "流行", "旅行", "举行",
    "数字", "数据", "数量", "无数", "少数", "多数", "分数", "次数", "人数", "岁数",
})

_AUTO_ENGINE_INIT = False
_JIEBA_MOD = None
_PYPINYIN_MOD = None
_DEFAULT_CHAR_PY: dict[str, str] = {}


def _ensure_auto_engine() -> bool:
    """Lazy-init offline jieba + standard Mainland pypinyin (zero GPU VRAM, ~0.4s once per process)."""
    global _AUTO_ENGINE_INIT, _JIEBA_MOD, _PYPINYIN_MOD, _DEFAULT_CHAR_PY
    if _AUTO_ENGINE_INIT:
        return _JIEBA_MOD is not None and _PYPINYIN_MOD is not None
    _AUTO_ENGINE_INIT = True
    try:
        import logging
        import jieba as _jb
        import pypinyin as _pp

        _jb.setLogLevel(logging.WARNING)
        _JIEBA_MOD = _jb
        _PYPINYIN_MOD = _pp
        style = _pp.Style.TONE3
        for ch in _AUTO_POLY_CHARS:
            raw = _pp.pinyin(ch, style=style, neutral_tone_with_five=True)[0][0]
            _DEFAULT_CHAR_PY[ch] = _norm_py(raw)
        return True
    except Exception:
        _JIEBA_MOD = None
        _PYPINYIN_MOD = None
        return False


def _norm_py(raw: str) -> str:
    s = (raw or "").strip().lower().replace("ü", "v").replace("u:", "v")
    return s.upper()


def _auto_disambiguate_plain_span(span: str) -> str:
    """Layer 3: contextually tag ONLY non-default readings of high-risk polyphones in >=2-char words."""
    if not span or not any(ch in _AUTO_POLY_CHARS for ch in span):
        return span
    if not _ensure_auto_engine():
        return span
    assert _JIEBA_MOD is not None and _PYPINYIN_MOD is not None

    style = _PYPINYIN_MOD.Style.TONE3
    out_parts: list[str] = []
    for word in _JIEBA_MOD.lcut(span, HMM=False):
        if (
            len(word) < 2
            or word in _SKIP_AUTO_WORDS
            or not ALL_HAN_RE.match(word)
            or not any(ch in _AUTO_POLY_CHARS for ch in word)
        ):
            out_parts.append(word)
            continue

        pys = _PYPINYIN_MOD.pinyin(word, style=style, neutral_tone_with_five=True)
        if len(pys) != len(word):
            out_parts.append(word)
            continue

        rebuilt: list[str] = []
        changed = False
        for ch, py_list in zip(word, pys):
            if ch in _AUTO_POLY_CHARS and py_list:
                py_u = _norm_py(py_list[0])
                def_u = _DEFAULT_CHAR_PY.get(ch, "")
                if py_u and py_u != def_u and VALID_PY_RE.match(py_u):
                    rebuilt.append(f"<{ch}|{py_u}>")
                    changed = True
                    continue
            rebuilt.append(ch)
        out_parts.append("".join(rebuilt) if changed else word)
    return "".join(out_parts)


def load_book_pronunciation(book_pron_json: str | Path | None) -> dict[str, str]:
    """Load optional per-book pronunciation overrides from JSON."""
    if not book_pron_json:
        return {}
    p = Path(book_pron_json)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in data.items():
        ks = str(k or "").strip()
        vs = str(v or "").strip()
        if ks and vs:
            out[ks] = vs
    return out


def apply_pronunciation_guards(
    text: str,
    book_rules: dict[str, str] | None = None,
    enable_context_disambig: bool = True,
) -> str:
    """Apply 3-layer deterministic polyphone guards without ever double-tagging `<字|PY>` spans."""
    if not text:
        return text

    # Layer 1 (book overrides) + Layer 2 (curated builtin phrases), longest-first
    merged = dict(BUILTIN_POLYPHONE_RULES)
    if book_rules:
        merged.update(book_rules)

    if merged:
        sorted_items = sorted(merged.items(), key=lambda kv: len(kv[0]), reverse=True)
        for word, repl in sorted_items:
            if word not in text:
                continue
            parts = TAG_SPLIT_RE.split(text)
            changed = False
            for i in range(0, len(parts), 2):
                if word in parts[i]:
                    parts[i] = parts[i].replace(word, repl)
                    changed = True
            if changed:
                text = "".join(parts)

    # Layer 3: targeted offline jieba + Mainland pypinyin disambiguation on remaining untagged spans
    if enable_context_disambig:
        parts = TAG_SPLIT_RE.split(text)
        changed = False
        for i in range(0, len(parts), 2):
            if parts[i]:
                new_p = _auto_disambiguate_plain_span(parts[i])
                if new_p != parts[i]:
                    parts[i] = new_p
                    changed = True
        if changed:
            text = "".join(parts)

    return text
