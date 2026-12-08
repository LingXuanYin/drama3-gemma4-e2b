"""Topic filter for the train set (train only; stats and eval never go through it).

Three categories, as the training-data review asked:
  politics  political figures and official commentary (Chinese and foreign leaders, past and present, party and
            state offices, elections, protests and uprisings, the political movements and events people argue about)
  sexual    sexual content (acts, organs, sex work, pornography, explicit wording)
  violence  gore, death by violence, suicide and war (bloodshed, corpses, killings, torture, bombing, war)

A sentence is flagged when any term of a category occurs in it, after NFKC and the removal of
whitespace. Matching is by substring with no word boundaries, so the lists over-drop on purpose:
the pool is much bigger than the train set needs. Every drop is counted per source in the manifest.
"""

from __future__ import annotations

import re
import unicodedata

POLITICS = (
    # Chinese leaders, past and present; earlier dynasties' rulers and officials are not listed
    "习近平", "习总书记", "李克强", "江泽民", "胡锦涛", "温家宝", "朱镕基", "毛泽东", "毛主席", "邓小平",
    "周恩来", "刘少奇", "朱德", "林彪", "江青", "四人帮", "华国锋", "赵紫阳", "胡耀邦", "彭德怀", "薄熙来",
    "王岐山", "蔡奇", "李强", "王沪宁", "汪洋", "孙中山", "蒋介石", "蒋经国", "宋美龄", "宋教仁", "汪精卫",
    "袁世凯", "张作霖", "张学良", "李登辉", "陈水扁", "马英九", "蔡英文", "达赖", "班禅",
    # foreign leaders
    "特朗普", "拜登", "奥巴马", "克林顿", "小布什", "布什", "里根", "尼克松", "肯尼迪", "普京", "叶利钦",
    "戈尔巴乔夫", "赫鲁晓夫", "斯大林", "列宁", "希特勒", "纳粹", "墨索里尼", "戈培尔", "希姆莱", "丘吉尔", "罗斯福",
    "戴高乐", "撒切尔", "默克尔", "安倍晋三", "安倍", "菅直人", "李光耀", "李显龙", "金正恩", "金正日",
    "金日成", "胡志明", "波尔布特", "萨达姆", "卡扎菲", "穆巴拉克", "马哈迪", "纳吉布", "翁山苏姬",
    "本拉登", "甘地", "曼德拉", "阿萨德", "马克龙", "泽连斯基", "岸田文雄", "野田佳彦",
    # Korean, Taiwanese and Hong Kong leaders and officials
    "文在寅", "朴槿惠", "李明博", "尹锡悦", "金大中", "卢武铉", "赖清德", "韩国瑜", "柯文哲", "宋楚瑜",
    "郭台铭", "林郑月娥", "梁振英", "董建华", "黎智英",
    # offices and institutions
    "总书记", "国家主席", "政治局", "中央委员", "中纪委", "纪委", "中共", "中国共产党", "共产党", "国民党",
    "民进党", "共和党", "民主党", "保守党", "自民党", "社会党", "公民党", "民主进步党",
    "执政党", "反对党", "政党", "省委", "市委", "县委", "区委", "书记", "省长", "市长", "县长",
    "总理", "总统", "首相", "议员", "国会", "内阁", "政协", "人大代表", "官员", "政府官员", "选举",
    "政变", "独裁", "专制", "国务院", "白宫", "克里姆林宫", "中南海", "外交部", "国防部", "议长",
    "议会", "竞选", "执政", "首席部长", "国民政府", "总统大选",
    # officials' conduct, political movements and events
    "周永康", "令计划", "徐才厚", "孙政才", "郭伯雄", "王立军",
    "反腐", "落马", "双规", "贪污", "受贿", "贪腐", "腐败", "六四", "天安门事件", "民运", "八九民运",
    "维权", "文革", "文化大革命", "大跃进", "反右", "反右运动", "反右派", "三反五反", "四清", "整风运动",
    "大饥荒", "白色恐怖", "二二八事件", "颜色革命", "茉莉花革命", "阿拉伯之春", "占领中环", "雨伞运动",
    "反送中", "修例风波", "台独", "港独", "藏独", "疆独", "西藏独立", "新疆独立", "香港独立", "台湾独立",
    "台湾问题", "南海争端", "南海问题", "钓鱼岛", "集中营", "新疆再教育", "法轮功", "颠覆国家政权",
    "独岛", "尖阁诸岛", "外蒙古", "东突厥斯坦", "两会", "一国两制", "苏维埃",
    # rights activists and dissidents
    "刘晓波", "魏京生", "陈光诚", "艾未未", "吾尔开希", "热比娅", "丁子霖", "许志永",
    # protest, uprising, and talk of them
    "示威", "抗议", "镇压", "起义", "暴动", "暴乱", "骚乱", "叛乱", "反政府", "当局", "一党专政", "反对派", "政敌",
    # modern politicians, named with their state; the bare words would also drop dynastic officials' bios
    "政客", "国政治人物", "国政治家", "政治犯", "政治迫害", "政治斗争", "政治运动", "政治事件", "独裁者",
)

SEXUAL = (
    "性交", "做爱", "性爱", "性行为", "性器官", "性关系", "性欲", "性伴侣", "性虐", "性侵", "性暴力",
    "性感", "性癖", "性交易", "性生活", "性事", "强奸", "轮奸", "强暴", "猥亵", "嫖娼", "嫖客", "卖淫",
    "妓女", "妓院", "援交", "性工作者", "色情", "情色", "淫乱", "淫荡", "淫秽", "淫欲", "裸体", "裸露",
    "赤裸", "脱光", "阴茎", "阴道", "阴蒂", "阴唇", "阴囊", "乳头", "春药", "自慰", "手淫", "口交", "肛交",
    "射精", "性高潮", "裸照", "成人片", "成人视频", "三级片", "黄片", "春宫", "情欲", "情趣用品", "生殖器",
    "勃起", "性器", "爱液", "啪啪", "约炮", "一夜情", "乱伦", "上床", "安全套",
    "脱衣舞", "裸舞", "性奴", "性玩具", "私处",
)

VIOLENCE = (
    # bloodshed and corpses
    "血腥", "血淋淋", "鲜血", "血泊", "血流", "流血", "喷血", "溅血", "尸体", "尸首", "尸骨", "死尸", "碎尸",
    "分尸", "肢解", "斩首", "砍头", "割喉", "挖眼", "开膛", "凌迟", "腰斩",
    # killing, death by violence, suicide
    "斩杀", "砍杀", "砍死", "砍伤", "屠杀", "大屠杀", "屠城", "屠村", "屠戮", "残杀", "杀害", "谋杀", "杀死",
    "杀人", "被杀", "枪杀", "枪击", "射杀", "刺杀", "暗杀", "击毙", "击杀", "毙命", "殒命", "丧命", "遇害",
    "殉难", "惨死", "虐杀", "虐尸", "灭门", "凶杀", "处死", "处决", "死刑", "枪毙", "枪决", "行刑", "自杀",
    "自焚", "割腕", "上吊", "跳楼", "轻生", "投河", "投毒", "服毒", "自尽", "寻死", "杀了", "打死",
    "弄死", "绑架", "人质", "挟持", "劫持", "凶手", "杀戮", "血案", "惨案", "命案", "凶案", "行凶", "枪伤",
    "剿",  # 剿 covers 围剿, 剿匪, 剿灭
    # torture and abuse
    "虐待", "酷刑", "拷打", "刑讯", "暴行", "殴打", "毒打", "施暴", "家暴", "暴力",
    # war and attacks
    "战争", "战乱", "战役", "战斗", "作战", "交火", "交战", "战俘", "伤亡", "阵亡", "死伤", "攻打", "攻陷",
    "讨伐", "征讨", "敌军", "日军", "军阀", "抗日", "围攻", "炸弹", "炸死", "爆炸袭击",
    "轰炸", "空袭", "炮击", "导弹", "枪林弹雨", "恐怖袭击", "恐袭", "恐怖分子", "恐怖主义",
    "种族灭绝", "枪战", "械斗", "歼灭", "军队", "停火", "政府军",
)

CATEGORIES = {"politics": POLITICS, "sexual": SEXUAL, "violence": VIOLENCE}

_WS = re.compile(r"\s+")
_PATTERNS = {
    name: re.compile("|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True)))
    for name, terms in CATEGORIES.items()
}


def normalize(text: str) -> str:
    """What the scanner reads: NFKC, no whitespace."""
    return _WS.sub("", unicodedata.normalize("NFKC", text))


def flags(text: str) -> tuple[str, ...]:
    """The categories the text falls in, in CATEGORIES order; empty when the text is clean."""
    scanned = normalize(text)
    return tuple(name for name, pattern in _PATTERNS.items() if pattern.search(scanned))


def is_flagged(text: str) -> bool:
    return bool(flags(text))
