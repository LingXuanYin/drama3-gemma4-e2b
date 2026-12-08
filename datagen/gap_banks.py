"""Hand-written text banks for datagen.scene3_gaps (the Stage-2 gaps: languages, dialects, emotion that matches the words).

Every line is new writing: none is copied from the scene3 eval bank (eval/d3eval/scene3_requests.py; a test checks no line
of the eval requests appears here). Lines are split on "|".
"""

# ---- emotion: the words carry the feeling, so the cue and the line agree (scene3_synth's walks do not) ----
EMOTION_LINES = {
    "happy": "太好了，我们终于考上同一所大学了！|你看，这是我第一次自己做的蛋糕，居然成功了！|今天发工资了，晚上我请大家吃火锅！"
             "|我妈说周末要来看我，我高兴得一晚上没睡着。|中奖了！真的中奖了，我没看错吧？|他答应我了，他说愿意跟我一起去旅行。"
             "|这件衣服正好合身，颜色我也特别喜欢。|小猫终于肯让我抱了，它还冲我呼噜呢。|我们队赢了，整整赢了十分！|你回来啦，我就知道你会赶上晚饭。|我的画被选进展览了，下个月就能挂出来！|奶奶的病好了，医生说下周就能出院。|你记得我的生日？我还以为大家都忘了呢！|今年的橘子特别甜，你快尝一个。|我们的小店今天第一次排起了长队！",
    "excited": "快快快，演唱会的票开抢了，就差最后一秒！|你猜怎么着，我们的方案被老板选中了！|天哪，流星雨来了，快看那边！"
               "|我等这一天等了整整三年，终于要出发了！|进了进了，最后一秒绝杀！|快过来看，我们的小树发芽了！"
               "|明天就放假了，我已经把行李都收拾好了！|他向我求婚了，就在刚才，就在餐厅里！|飞机马上起飞了，我第一次出国！|快看快看，熊猫宝宝在翻跟头！|报名通过了，我可以参加决赛了！|彩票对上五个号码了，就差一个！|来了来了，烟花要开始放了！",
    "sad": "外婆走的那天，院子里的桂花刚好开了。|我一直以为还有时间，可是他再也不会回来了。|那封信我写了很久，最后还是没有寄出去。"
           "|小时候住的老房子，上个月被拆掉了。|他说我们不合适，就这么一句话，三年就结束了。|我把它的小碗洗干净收起来了，再也用不上了。"
           "|对不起，我真的已经尽力了，可还是没能留住你。|毕业以后，大家就各奔东西，再也没聚齐过。|他走的时候，连一句再见都没来得及说。|我把我们的照片一张一张收进了盒子里。|那只流浪猫，再也没有来过窗台。|妈妈的头发，什么时候白了这么多。|我等了一整夜，电话一直没有响。",
    "angry": "你到底有没有把我说的话放在心上？|我说了多少遍了，不要随便动我的东西！|这已经是第三次了，你还想让我怎么相信你？"
             "|别再找借口了，错了就是错了！|谁允许你把这件事告诉别人的？|你知不知道，大家为了这个项目熬了多少个通宵！"
             "|够了！我不想再听你解释了！|拿了钱不办事，你还有脸来找我？|你凭什么替我做决定？|说好的事情，你转头就忘得一干二净！|这是我辛辛苦苦攒下的钱，你就这么拿走了？|一次两次也就算了，你还要骗我多少次？|你给我站住，把话说清楚再走！",
    "nervous": "等一下就要上台了，我的手一直在抖。|面试官会不会问我那个问题，我还没准备好。|电话一直没人接，他不会出什么事吧？"
               "|检查结果下午才出来，我坐也不是站也不是。|我好像把钥匙落在屋里了，门已经锁上了。|老师在点名，我的作业还没写完。"
               "|这条路黑漆漆的，你走慢一点，等等我。|成绩马上就要公布了，我不敢看。|他就在后面，别回头，走快点。|万一明天下雨，比赛是不是就取消了？|我第一次见你父母，穿这样会不会太随便？|账单怎么少了一笔，我是不是算错了？|心跳得好快，我说话是不是在发抖？",
    "surprised": "什么？你说你下个月就要结婚了？|这么大的房子，真的是你一个人买的？|你怎么会在这儿？我还以为你在国外呢！"
                 "|原来送花的人一直是你啊！|这道题你居然一分钟就做出来了？|下雪了！六月份竟然下雪了！"
                 "|他就是那个作者？看起来比我还年轻。|我的天，这只狗居然会自己开门。|等等，这些都是你一个人做的？|你不是说今天不回来吗？|这封信居然是二十年前寄出的！|原来我们是同一天生日！|他竟然把整本书都背下来了？",
    "fear": "你听，楼上好像有人在走路，可是楼上明明没人住。|别关灯，求你了，我真的不敢一个人待着。|刚才窗外有个影子一闪就不见了。"
            "|手机只剩百分之一的电，前面一个人都没有。|那扇门自己开了，我发誓我没有碰它。|我们还是回去吧，这个山洞太深了。|电梯突然停了，灯也灭了。|有人一直跟在我们后面，已经跟了三条街。|我好像听见床底下有声音。|雷打得这么响，房子不会塌吧？|别丢下我一个人，求你了。",
    "warm": "外面冷，把我的围巾戴上吧。|没关系，慢慢来，我一直在这儿等你。|你辛苦了，先喝口热汤，暖暖身子。"
            "|不管发生什么，家里的灯都会给你留着。|这是我给你织的手套，有点歪，你别嫌弃。|累了就靠着我睡一会儿，到站了我叫你。|饿了吧？锅里给你留了饺子。|别担心，明天我陪你一起去。|下雨了，我来接你，你在门口等我。|这么晚了，到家记得给我发个消息。|你做得已经很好了，别对自己太苛刻。",
    "tender": "晚安，明天醒来第一眼，我就想看到你。|你笑起来的样子，比星星还好看。|我记得你说过喜欢下雪，所以我带你来看雪了。"
              "|把手给我，这样走路就不会冷了。|不管多久，我都会等你回来。|你睡吧，我就坐在这儿陪着你。|以后的每一个冬天，我都想和你一起过。|我喜欢你，从很久很久以前就喜欢了。|手都冻红了，快放进我口袋里。|别怕，有我在，什么都不用怕。",
    "cold": "你的事，跟我有什么关系。|我说过了，不需要你的同情。|出去，把门带上。|结果我已经知道了，不必再解释。"
            "|你要走就走，没人拦着你。|这份合同，签不签随你。|我们之间，没什么好谈的。|你哭也没用，规定就是规定。|随便你，反正跟我没关系。|这种话，留着跟别人说吧。",
    "sarcastic": "哟，大忙人终于想起我们了？|你可真厉害，一个月迟到了二十次。|是是是，全世界就你一个人最聪明。"
                 "|哇，这么难吃的菜，也就你做得出来。|太好了，又加班，我简直开心死了。|您老人家终于肯起床了？|真行啊你，把厨房炸了还说是在做饭。|您真是贵人多忘事，又把约定忘了。|好棒哦，又是我一个人收拾残局。|你这么会说，怎么不去当演员呢？",
    "tired": "我已经连着加了三天班，眼睛都睁不开了。|让我躺五分钟，就五分钟。|今天走了两万多步，脚都不是自己的了。"
             "|改了十几遍，我实在想不出新的了。|别叫我，我只想睡到明天中午。|我连拿筷子的力气都没有了。|眼皮在打架，一个字都看不进去了。|让我歇一会儿，就一小会儿。|跑了一天，现在只想泡个热水澡。|今天的会开了八个小时，我脑子都空了。",
    "hushed": "嘘，别出声，他们就在门外。|小声点，宝宝刚睡着。|我告诉你一个秘密，你千万别说出去。"
              "|图书馆里不能大声说话，我们出去聊。|听，那边好像有动静，先别动。|嘘，老师在后面，快把手机收起来。|轻一点，别把爷爷吵醒了。|你靠近点，我只说给你一个人听。|外面有人，先别开灯。|悄悄地走，别让他们发现。",
    "firm": "这件事我已经决定了，谁劝都没用。|规矩就是规矩，任何人都不能例外。|我会负责到底，你们放心。"
            "|今天必须把问题解决，不解决谁都不许走。|我答应过的事，就一定做到。|从今天起，我说到做到。|这个底线，谁也不能碰。|不管多难，这条路我都要走下去。|我不同意，这件事没有商量的余地。|错了就认，没什么好推脱的。",
    "relieved": "还好还好，赶上最后一班车了。|检查结果出来了，什么事都没有。|总算找到你了，吓死我了。"
                "|论文终于交上去了，我可以好好睡一觉了。|孩子找到了，就在楼下的超市里。|飞机终于平安落地了。|还好你没事，我一路上都在担心。|钱包找回来了，里面的东西一样不少。|总算考完了，结果怎样都无所谓了。|雨停了，比赛可以照常进行了。",
    "pleading": "求求你了，再给我一次机会好不好？|你就帮我这一次，以后我什么都听你的。|别走，好吗？我们再谈一谈。"
                "|医生，求您救救他，他才十岁。|就这一次，你就原谅我吧。|别挂电话，听我把话说完，好不好？|求求你，让我再看他一眼。|我真的需要这份工作，请再考虑一下。|你别哭了，你要什么我都答应你。",
}
# the cue families of datagen.scene3_synth.CUES the emotion kind uses for each bank (the first state; a few rows switch once)
EMOTION_CUES = {
    "happy": ("happy, bright voice", "very happy", "cheerful", "smiling voice", "delighted"),
    "excited": ("excited", "thrilled", "enthusiastic, hurried", "extremely excited"),
    "sad": ("sad, quiet", "crying quietly", "voice breaking", "downcast, slow", "heartbroken"),
    "angry": ("very angry", "angry, loud", "furious", "shouting, angry"),
    "nervous": ("nervous, hurried", "anxious", "trembling voice", "panicked"),
    "surprised": ("surprised", "shocked", "astonished", "in disbelief"),
    "fear": ("scared, trembling", "terrified, hushed", "frightened", "afraid, shaky"),
    "warm": ("warm, gentle", "gentle", "soothing", "caring, soft"),
    "tender": ("tender, soft", "loving, soft", "intimate, low voice"),
    "cold": ("cold, clipped", "icy, aloof", "flat, indifferent"),
    "sarcastic": ("sarcastic, mock praise", "dry, mocking", "teasing"),
    "tired": ("exhausted", "raspy, tired", "weary, slow", "sleepy"),
    "hushed": ("whispering", "hushed voice", "almost a whisper", "low, hushed"),
    "firm": ("firm, serious", "determined", "stern, steady"),
    "relieved": ("relieved, warm", "relieved", "breathless, relieved"),
    "pleading": ("pleading", "begging, tearful", "desperate, soft"),
}
EMOTION_EVENTS = {
    "happy": ("[small laugh]", "[laughs]"), "excited": ("[laughs]", "[gasping]"), "sad": ("[sighs]", "[shaky breath]", "[sniffles]"),
    "angry": ("[heavy breathing]", "[scoffs]"), "nervous": ("[shaky breath]", "[gasping]"), "surprised": ("[gasping]",),
    "fear": ("[shaky breath]", "[gasping]", "[panting]"), "warm": ("[small laugh]", "[hums]"), "tender": ("[small laugh]", "[sighs]"),
    "cold": ("[scoffs]",), "sarcastic": ("[scoffs]", "[small laugh]"), "tired": ("[sighs]", "[yawns]"), "hushed": ("[hums]",),
    "firm": ("[sighs]",), "relieved": ("[sighs]", "[small laugh]"), "pleading": ("[sniffles]", "[shaky breath]"),
}
# nonverbal-only and breathing rows: an event alone between clauses
NONVERBAL_ONLY = ("[laughs]", "[sighs]", "[gasping]", "[panting]", "[coughs]", "[clears throat]", "[yawns]", "[sniffles]", "[hums]",
                  "[heavy breathing]", "[shaky breath]", "[small laugh]")

# ---- dialects: written in the dialect itself (models_scene3.md "Cross-language and accent": no dialect tag, no cue) ----
DIALECT_LINES = {
    "sichuan": "今天这个天，热得遭不住哦。|你莫急嘛，慢慢说，我听到起的。|这家的担担面，安逸得很！|走嘛，我们一路切逛街。"
               "|你咋个又把钥匙搞落了喃？|那个娃儿乖得很，见人就喊嬢嬢。|晚上切吃串串嘛，我请客。|这事你放心，包在我身上，要得！"
               "|哎呀，你莫要冒皮皮了，哪个信你嘛。|下雨了，赶紧把衣服收进屋头来。|他摆龙门阵摆了一下午，还没摆完。"
               "|老子今天硬是累惨了，脚杆都走软了。|你看嘛，我就说他要迟到噻。|这个价钱太贵了，便宜点儿嘛老板。"
               "|这道菜辣得很，你吃得惯不？|莫得事，莫得事，摔一跤算啥子嘛。|你娃硬是要得，一个人把活路都做完了。|今天赶场的人多得很，挤都挤不进切。|莫慌，等我把这碗面吃完再走。|哎哟喂，这个月的电费咋个恁个多哦。|你听我说嘛，这个事情硬是怪不到我。|妹儿，帮我拿两瓶冰粉过来。|他那个人就是嘴巴凶，心头好得很。|走走走，切河边吹哈风。|你一天到黑耍手机，眼睛还要不要了嘛。|这个娃儿好乖哦，嬢嬢给你买糖吃。|下回再这个样子，我就不得理你了哈。|楼下新开了一家火锅，听说味道巴适惨了。|你慢慢走，莫遭车子碰到了。|我昨晚上做梦，梦到自己中了大奖。|这件衣服好看是好看，就是贵得吓人。|搞快点，车子都要开了！|你说啥子？我没听清楚，再说一遍嘛。|今天太阳好大，晒得人脑壳都昏了。|你看他那个样子，笑死个人了。|算了算了，这回就饶了你嘛。",
    "cantonese": "你食咗饭未啊？|今日好热，我哋去饮杯冻柠茶啦。|唔使客气，大家都系老朋友。|佢讲嘢好快，我听唔明。"
                 "|呢间铺头嘅烧鹅好正，你试下啦。|我而家好攰，想返屋企瞓觉。|你咪咁大声啦，啲人睇住你啊。"
                 "|听日落雨，记得带遮啊。|唔好意思，我迟到咗十分钟。|呢件衫几多钱啊？|你做乜嘢咁唔开心啊？"
                 "|我哋一齐去行街好唔好？|佢啱啱打电话嚟，话今晚唔返嚟食饭。|好耐冇见，你最近点啊？|我今朝起身迟咗，差啲赶唔切返工。|你睇下呢个，係咪好得意啊？|唔该你帮我拎住先，我去买飞。|佢成日都係咁，讲完就唔记得。|我哋今晚去边度食饭好啊？|呢度啲风景真係好靓。|你唔使担心，我一阵就返到嚟。|啲餸凉晒喇，快啲食啦。|佢话听日先至得闲。|我真係顶唔顺佢啲脾气。|你搞掂咗未啊？大家等紧你。|今日个天好好，不如去海边行下。|你识唔识讲普通话啊？|我好掛住屋企人。|唔好喊啦，有咩事慢慢讲。|呢部手机我用咗三年，都未坏过。",
    "dongbei": "哎呀妈呀，这天儿也太冷了，冻得我直哆嗦。|你瞅啥呢？赶紧过来搭把手。|这事儿整得，真是闹心。"
               "|别磨叽了，麻溜儿地上车。|那疙瘩老远了，走着得半拉钟头。|你可拉倒吧，谁信你那一套啊。"
               "|今儿个整点儿酸菜炖粉条，贼拉香。|这孩子咋这么虎呢，啥都敢干。|嘎哈呢？大半夜的不睡觉。"
               "|老铁，这事儿你得帮我一把。|唠了一宿的嗑，嗓子都哑了。|你这人咋这么能嘚瑟呢。|外头埋汰，进屋换双鞋。|你这话说的，我咋听着这么别扭呢。|走，整两个菜，咱哥俩好好唠唠。|这雪下得，把道都给封上了。|你可别跟我扯犊子了。|这孩子长得真俊，跟他妈一个样。|大冷天的，穿这么点儿，不冻得慌啊？|我跟你说，这事儿你就把心放肚子里。|瞅你那熊样，有啥大不了的。|咱家那旮旯，冬天零下三十多度。|这菜咸了吧唧的，盐放多了。|你别吱声，听我把话说完。|整挺好，就这么干。|他那人可埋汰了，袜子一个礼拜不换。|这破车，一到冬天就打不着火。|妈呀，吓我一跳，你咋跟个鬼似的。|别得瑟了，赶紧回家吃饭去。",
}

# ---- languages ----
# inline: a few words of another language inside a Chinese sentence (scene3 "Language tags"); {W} is the wrapped words
INLINE_TEMPLATES = (
    "这个{W}你先别管，我来处理。", "刚才他说了一句{W}，我愣了好一会儿。", "我在本子上写下了{W}这几个字。", "你知道{W}是什么意思吗？",
    "她每次见到我都会说{W}。", "海报上大大地写着{W}。", "明天的主题就叫{W}，你觉得怎么样？", "老师让我们反复念{W}，念到熟为止。",
    "他用很标准的发音说了{W}，大家都鼓掌了。", "那首歌的名字叫{W}，我特别喜欢。", "我们约好了，见面先说{W}。",
    "菜单最上面写着{W}，看起来很贵。", "你再说一遍，{W}，对，就是这样。",
)
INLINE_WORDS = {
    "english": ("good morning", "nice to meet you", "see you tomorrow", "I love you", "happy new year", "game over", "let's go",
                "never give up", "welcome home", "good job", "trust me", "keep going", "long time no see", "excuse me",
                "what a surprise", "deal", "cheers", "check please", "smart", "brunch", "latte", "office", "weekend plan",
                "presentation", "update", "schedule", "budget", "flight", "museum", "Hollywood", "New York", "Harry Potter",
                "Christmas", "Valentine's Day", "basketball", "marathon", "podcast", "streaming", "online meeting", "download"),
    "japanese": ("ありがとう", "おはようございます", "こんにちは", "さようなら", "すみません", "いただきます", "ごちそうさまでした",
                 "おやすみなさい", "大丈夫", "かわいい", "すごい", "よろしくお願いします", "お疲れ様でした", "ただいま", "おかえり",
                 "いってきます", "桜", "お花見", "ラーメン", "東京", "先輩", "がんばって", "本当に", "またね", "美味しい"),
    "korean": ("안녕하세요", "감사합니다", "사랑해요", "괜찮아요", "화이팅", "맛있어요", "잘 자요", "미안해요"),
    "french": ("bonjour", "merci beaucoup", "c'est la vie", "au revoir", "bon appétit", "je t'aime", "croissant", "Paris"),
    "spanish": ("hola", "gracias", "buenos días", "adiós", "te quiero", "fiesta"),
    "german": ("guten Tag", "danke schön", "auf Wiedersehen", "Kindergarten"),
}
# whole lines in another language (cross-language: the reference is Chinese, so the name is a pair; models_scene3.md
# "Put the character name first" and "Cross-language and accent")
WHOLE_LINES = {
    "english": "I can't believe it's already been ten years since we met.|Could you pass me the salt, please?"
               "|Don't worry, everything is going to be fine.|We missed the last train, so we walked home in the rain."
               "|Turn left at the bakery, and you'll see the station right in front of you.|I'm so proud of you, you really did it."
               "|Wait, did you hear that? Someone is at the door.|Honestly, I think we should start over from the beginning."
               "|The coffee here is terrible, but the view is worth it.|Happy birthday! Make a wish before you blow out the candles."
               "|Let me think about it and I'll call you tomorrow morning.|Why didn't you tell me earlier? I could have helped you."
               "|This is the best day of my life.|Please be quiet, the baby is finally asleep.|Hurry up, the movie starts in five minutes!"
               "|I'm sorry, I didn't mean to hurt your feelings.|The meeting has been moved to Thursday afternoon."
               "|Look at the stars tonight, they are so bright.|Thank you for everything you've done for me.|Are you serious? That's amazing news!",
    "japanese": "今日はとても楽しかったです、ありがとう。|すみません、駅はどこですか。|明日の朝、七時に迎えに行きます。"
                "|このケーキ、本当に美味しいね。|ちょっと待って、まだ準備ができていないの。|雨が降りそうだから、傘を持って行ってね。"
                "|久しぶりだね、元気だった？|もう遅いから、早く寝なさい。|あの映画、もう一度見たいな。|心配しないで、私がついているから。"
                "|週末は家族と海に行く予定です。|ごめんね、約束を忘れていたわ。",
    "korean": "오늘 날씨가 정말 좋네요.|내일 같이 영화 볼래요?|걱정하지 마세요, 다 잘 될 거예요.|이 음식 정말 맛있어요.",
}
# romanised and native names for the name pair of a whole-line row: [中文名|line-language name]
LANG_NAMES = {
    "english": ("Lin Wan", "Shen Yan", "Su Nian", "Gu Bai", "Jiang Ye", "Zhou Yan", "Xu Ran", "Lu Yuan", "Emma", "Lucas", "Olivia",
                "Daniel"),
    "japanese": ("林晩", "沈硯", "蘇念", "江野", "さくら", "はると", "ゆい", "そうた"),
    "korean": ("임완", "심연", "수념", "민준", "서연"),
}
LANG_CUES = {
    "english": ("calm", "warm, gentle", "cheerful", "nervous, hurried", "surprised", "a little sad", "excited"),
    "japanese": ("gentle", "cheerful", "calm", "shy, soft", "surprised"),
    "korean": ("cheerful", "warm, gentle", "calm"),
}


def lines(text: str) -> list[str]:
    return [part for part in text.split("|") if part]
