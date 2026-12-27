"""Deterministic H5 training complement. No pictures, VQA labels or held-out completions."""

from __future__ import annotations

import random

from moss_h4_data import hq, mc, require

# Isolate noun/relation/title controls, including multi-piece words and parallel descriptions.
NOUNS = """热气球|hot air balloon|只;乌龟|turtle|只;天鹅|swan|只;熊猫|panda|只;螃蟹|crab|只;小猫|kitten|只;山羊|goat|只;水獭|otter|只;蜻蜓|dragonfly|只;蝴蝶|butterfly|只;猫头鹰|owl|只;麻雀|sparrow|只;斑马|zebra|只;奶牛|cow|头;小鹿|deer|只;灰兔|rabbit|只;松鼠|squirrel|只;刺猬|hedgehog|只;火烈鸟|flamingo|只;啄木鸟|woodpecker|只;孔雀|peacock|只;企鹅|penguin|只;海豹|seal|只;金鱼|goldfish|条;骆驼|camel|只;鹈鹕|pelican|只;雪人|snowman|个;机器人|robot|个;布娃娃|doll|个;恐龙|dinosaur|只;小狗|puppy|只;陶罐|clay pot|个;玻璃瓶|glass bottle|只;台灯|desk lamp|盏;旅行箱|suitcase|只;化妆镜|mirror|面;木勺|wooden spoon|把;扳手|wrench|把;玩具火车|toy train|辆;锤子|hammer|把;羽毛|feather|根;枕头|pillow|只;手提包|handbag|个;网球|tennis ball|个;棒球帽|baseball cap|顶;凉鞋|sandal|只;草帽|straw hat|顶;收音机|radio|台;照相机|camera|台;算盘|abacus|个;胶卷|film roll|卷;打字机|typewriter|台;手表|watch|块;长笛|flute|支;萨克斯管|saxophone|支;大提琴|cello|把;吉他|guitar|把;风筝|kite|只;拖拉机|tractor|辆;出租车|taxi|辆;卡车|truck|辆;公共汽车|bus|辆;三轮车|tricycle|辆;摩托车|motorcycle|辆;帆船|sailboat|艘;潜水艇|submersible|艘;灯塔|lighthouse|座;书柜|bookcase|个;长椅|bench|张;折凳|stool|张;画框|painting frame|个;水壶|water bottle|个;铜铃|bell|个;纸箱|cardboard box|个;蜡烛|candle|根;小刀|pocketknife|把;梳子|comb|把;毛笔|brush|支;铅笔|pencil|支;信封|envelope|只;票根|ticket|张;明信片|postcard|张;邮票|stamp|枚;剪刀|pair of scissors|把;别针|safety pin|枚;回形针|paper clip|枚;橡皮|eraser|块;怀表|pocket watch|块;牙刷|toothbrush|支;毛巾|towel|条;叶子|leaf|片;面包|loaf of bread|个;甜甜圈|doughnut|个;蛋糕|cake|块;冰淇淋|ice cream cone|个;饼干|cookie|块;鸡蛋|egg|个;西瓜|watermelon|个;柠檬|lemon|个;桃子|peach|个;橘子|tangerine|个;香蕉|banana|根;椰子|coconut|个;石榴|pomegranate|个;菠萝|pineapple|个;南瓜|pumpkin|个;玉米|corn cob|根;辣椒|pepper|个;胡萝卜|carrot|根;茄子|eggplant|个;茶杯|teacup|只;碟子|plate|只;水晶球|crystal ball|个;郁金香|tulip|朵;向日葵|sunflower|朵;百合花|lily|朵;海星|starfish|只;贝壳|seashell|枚;鹅卵石|pebble|颗;松果|pinecone|颗;纽扣|button|枚;骰子|die|颗;糖果|candy|颗;圆环|ring|个;三角形|triangle|个;正方形|square|个;圆形|circle|个;五角星|star|颗;月牙|crescent moon|个"""
NOUNS = [tuple(x.split("|")) for x in NOUNS.split(";")]
COLORS = list(
    zip(
        "红色 橘色 青色 深绿色 白色 黑色 米色 青绿色 金色 亮黄色 淡蓝色 紫色 灰色 宝蓝色 银色 粉色 棕色 天蓝色 浅绿色 朱红色".split(),
        "red orange cyan dark-green white black beige teal gold bright-yellow pale-blue purple gray royal-blue silver pink brown sky-blue light-green scarlet".split(),
        strict=True,
    )
)
STYLES = list(
    zip(
        "俯视摄影 白底商品照 手绘水彩画 简洁的平面插画 写实摄影 儿童绘本插画 黑白线稿 复古招贴画 白底静物摄影 黏土模型 纸雕 清晰的油画".split(),
        "overhead photography|studio photo on white|hand-painted watercolor|clean flat illustration|realistic photograph|children’s book illustration|ink drawing|retro poster|still life on a white ground|clay model|paper sculpture|oil painting".split(
            "|"
        ),
        strict=True,
    )
)
LETTERS = "安北舟遥河岗灯沙岛屿墨行光南岛树桥里云清平晚海衣夜渔冬波荷时晴白小城风岸新湖家日星蓝金竹花风灵美林市春石木音诗书乐溪谷山港鸟露梨叶直森灵夏好庭野草原光原空辰谷泉山点味甘森石巷路里香原来百清一亭茶香屋店堂社坊館川岛镇台堂书语静原味田犬猫木笛长云松鹤竹东红图画展小鹿桃秋南锦梦兰光泉湾绿林园旅之心野屋园南昼世北灯松香米纸字唱片木町行橘河岸街角巷子旧书集市晴天美术窗衣阁云田间豆花柚子之光印象短歌车站公园杂货果园树叶四季花开松雪黎明雨雾时光旅行回声"
WORDS = "WHITE MAY FOG VALLEY WILD RED GREY RIVER DREAM SUN BEAN TRAIL SEA BLUE NORTH SAND LIGHT ROAD VIEW FLOOR FOX MASK OPEN LAND LANE SNOW RAIN MILK SWEET ROCK RISE MAPLE MINT AQUA MELODY RAY SKY POST LAKE GARDEN VISIT OLD SALT RIDGE GREEN TEA FLOWER REST PINE PORT CLOUD WAVES BAY HILL HOUSE NOON DAILY HAPPY ISLE GOOD BOOK DAY SHOP BLOOM MOON WATER STAR NIGHT PARK WEST EAST BREAD PLANT LIFE LEAF BEST WOOD CAFE WALK PET BLUE PAPER TREE CITY BOX DOOR FLY FRUIT AIR FOREST CREAM CORNER CINEMA PIZZA ART FOOD MUSIC TRAIN HOTEL WEEKEND PLAY BEACH SUNSET WATERFALL RAINBOW STONE DAYLIGHT GARDEN BERRY HONEY GLASS GOLD DUST LOVE WIND FALL FIRE BIRD FARMS FRESH JUICE SHOP BEAR PHOTO MAIL FINE STORE TOWN KING HOTEL FAIR STAY CLUB CITY WORKS SOUTH CAT DOG FREE SLOW CAMP MOUNTAIN PASS DRINKS STATION HALL POND GRASS HARBOR STUDIO SHORE LINE MOONLIGHT BOOKS LIGHTS TOWER SPRING COLD BIRD MIX BUS SKYLINE WARM ROAD STOP SEVEN MUSEUM GIFT RIDGE MOON CRAFT CITY WALKS FRIDAY SUMMER PROUD CLOUDS COFFEE RETRO CAKE BIRD BIRDY DREAMS TICKET GATE HILL".split()


def plural(s):
    irregular = {
        "deer": "deer",
        "goldfish": "goldfish",
        "starfish": "starfish",
        "die": "dice",
        "leaf": "leaves",
        "pocketknife": "pocketknives",
        "loaf of bread": "loaves of bread",
        "pair of scissors": "pairs of scissors",
        "snowman": "snowmen",
    }
    if s in irregular:
        return irregular[s]
    if s.endswith(("s", "x", "ch", "sh")):
        return s + "es"
    if s.endswith("y") and s[-2] not in "aeiou":
        return s[:-1] + "ies"
    return s + "s"


def title(r, zh):
    if zh:
        return "".join(r.choices(LETTERS, k=r.choice([2, 2, 3, 4, 4, 5])))
    if r.random() < 0.2:
        return "".join(r.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=r.randint(3, 8)))
    return " ".join(r.sample(WORDS, r.choice([1, 1, 2, 2, 3])))


def generate(seed=50501):
    rows = []
    seen = set()
    for kind, n in [
        ("place", 4096),
        ("count", 4096),
        ("sign", 3072),
        ("poster", 2048),
        ("detail", 3072),
    ]:
        for lang in (0, 1):
            zh = lang == 0
            r = random.Random(f"{seed}-{kind}-{lang}")
            choose = r.choice
            for j in range(n):
                for attempt in range(100):
                    obj, obj2, obj3 = r.sample(NOUNS, 3)
                    a, b, c = [q[lang] for q in (obj, obj2, obj3)]
                    u, v, w = [q[lang] for q in r.sample(COLORS, 3)]
                    style = choose(STYLES)[lang]
                    word = title(r, zh)
                    if kind == "place":
                        rel = (
                            choose(
                                "左侧 右侧 上方 下方 旁边 前面 后方 左下方 右上方".split()
                            )
                            if zh
                            else choose(
                                "to the left of|to the right of|above|below|beside|in front of|behind|diagonally above|just beneath".split(
                                    "|"
                                )
                            )
                        )
                        text = (
                            choose(
                                [
                                    f"{style}，{v}{b}的{rel}有{u}{a}，{c}在远处。",
                                    f"把{u}的{a}放在{b}的{rel}。背景为{w}。{style}。",
                                    f"{style}，左边是{u}{a}，中间是{v}{b}，右边是{w}{c}。",
                                ]
                            )
                            if zh
                            else choose(
                                [
                                    f"A {u} {a} {rel} a {v} {b}, with a {c} in the distance. {style}.",
                                    f"{style}. Place a {u} {a} {rel} the {b} on a {w} background.",
                                    f"Left to right: a {u} {a}, a {v} {b} and a {w} {c}. {style}.",
                                ]
                            )
                        )
                    elif kind == "count":
                        k, m = r.sample(range(1, 10), 2)

                        def num(i):
                            return (
                                str(i)
                                if r.random() < 0.2
                                else (
                                    "一两三四五六七八九"[i - 1]
                                    if zh
                                    else "one two three four five six seven eight nine".split()[
                                        i - 1
                                    ]
                                )
                            )

                        f, g = num(k), num(m)
                        q = (
                            f"{f}{obj[2]}{u}{a}"
                            if zh
                            else f"{f} {u} {plural(a) if k != 1 else a}"
                        )
                        o = (
                            f"{g}{obj2[2]}{v}{b}"
                            if zh
                            else f"{g} {v} {plural(b) if m != 1 else b}"
                        )
                        text = (
                            choose(
                                [
                                    f"{style}。恰好{q}，整齐排成一排，放在{w}的桌面上。",
                                    f"画面上方是{q}，下方是{o}。每件物体分开。{style}。",
                                    f"{style}，在{b}周围均匀放着{q}，彼此不遮挡。",
                                ]
                            )
                            if zh
                            else choose(
                                [
                                    f"Exactly {q} in a single row on a {w} surface, {style}.",
                                    f"{q} at the top and {o} below them. No overlap. {style}.",
                                    f"{style} of {q} in a circle around a {b}. Keep them apart.",
                                ]
                            )
                        )
                    elif kind == "sign":
                        scene = (
                            choose(
                                "咖啡馆 书屋 菜市场 甜品铺 钟表店 花店 车站 画廊 餐厅 面包房 剧院 博物馆".split()
                            )
                            if zh
                            else choose(
                                "cafe bookstore market bakery boutique station museum restaurant gallery theater florist hotel".split()
                            )
                        )
                        text = (
                            choose(
                                [
                                    f"{scene}门口有一块{u}招牌，上面用{v}大字写着「{word}」。正面摄影。",
                                    f"{u}底的标签，上面只印着“{word}”，{v}横排大字，字迹清晰。",
                                    f"一张{u}卡片，中间是{v}毛笔字「{word}」，角上画着小{a}。",
                                    f"照片里有一块{u}路牌。文字是「{word}」，字体为{v}。",
                                ]
                            )
                            if zh
                            else choose(
                                [
                                    f'Front view of a {scene}. A {u} sign says "{word}" in large {v} letters.',
                                    f'A {u} sticker printed with only "{word}" in {v} capital letters. One line.',
                                    f'A {u} card with the {v} heading "{word}" and a small {a} in the corner.',
                                    f'A rectangular {u} road sign. The {v} text reads "{word}".',
                                ]
                            )
                        )
                    elif kind == "poster":
                        up = bool(r.getrandbits(1))
                        y = -210 if up else 109
                        v1 = -55 if up else -205
                        tb = [y, -196, y + 98, 196]
                        ob = [v1, -124, v1 + 234, 124]
                        where = (
                            ("上" if up else "下")
                            if zh
                            else ("above" if up else "below")
                        )
                        desc = (
                            f"{w}背景，{where}方标题「{word}」，另有{u}{a}。"
                            if zh
                            else f'{w} poster. {v} title "{word}" {where} a {u} {a}.'
                        )
                        text = hq._poster(
                            desc,
                            word,
                            (u + a if zh else u + " " + a),
                            tb,
                            ob,
                            v + ("横排大字" if zh else " uppercase letters"),
                        )
                    else:
                        surface = (
                            choose(
                                "麻布 玻璃台 木桌 花园 窗边 海滩 岩石 草丛 台阶".split()
                            )
                            if zh
                            else choose(
                                "linen|glass table|wooden table|garden|windowsill|beach|rocks|grass|steps".split(
                                    "|"
                                )
                            )
                        )
                        text = (
                            choose(
                                [
                                    f"柔和的晨光，{surface}上的{u}{a}，旁边有{v}的{b}，{style}。",
                                    f"{style}，一{obj[2]}{a}和一{obj2[2]}{b}，{w}背景，高清细节。",
                                    f"{style}。近景是{a}，背景虚化，{surface}上有{b}和{c}。",
                                ]
                            )
                            if zh
                            else choose(
                                [
                                    f"{style} of a {u} {a} next to a {v} {b} on the {surface} in soft morning light.",
                                    f"{style}. A {a} and a {b}. Plain {w} background, fine details.",
                                    f"A {a} in sharp focus with a blurry {b} and {c} on the {surface} in the background. {style}.",
                                ]
                            )
                        )
                    key = mc._fingerprint(text)
                    if key not in seen:
                        break
                else:
                    raise ValueError("Unable to build unique prompt")
                seen.add(key)
                terms = [term for term in (word, a, b, u, v) if term in text]
                spans = []
                for term in terms:
                    loc = text.index(term)
                    spans.append([loc, loc + len(term)])
                rows.append(
                    dict(
                        prompt=text,
                        spans=spans,
                        idx=len(rows),
                        group=f"extra-{len(rows)}",
                        split="train",
                        language="zh" if zh else "en",
                        source="extra_" + kind,
                    )
                )
    require(len(rows) == 32768 and len(seen) == 32768, "invalid extra dataset")
    return rows
