"""Locked bilingual image acceptance set A. No generated training examples or observed images used to score it."""

from __future__ import annotations

from collections import Counter

from moss_h4_prompts import poster


def heldout():
    out = []

    def add(cat, lang, text, checks, label=""):
        require = checks.split("|")
        if len(require) != 4:
            raise ValueError((text, checks))
        out.append(
            dict(
                id=f"a{len(out):03d}",
                category=cat,
                lang=lang,
                prompt=text,
                checks=require,
                text=label,
            )
        )

    scenes = [
        (
            "初冬清晨，河面漂着浮冰，一艘窄长的绿色渡船正在拱桥下穿行，远处是灰白色的老房子。纪实摄影。",
            "A green passenger boat.|Arched bridge over the river.|Ice floating in the water.|Pale houses visible on the far bank.",
        ),
        (
            "雨林深处，一条小瀑布流入碧绿的水潭，右侧岩壁上有一架掉漆的木梯。写实照片，潮湿的空气。",
            "A waterfall.|Green water below it.|A wooden ladder on the right.|Forest and rock surroundings.",
        ),
        (
            "傍晚，一家街角面包店透出橘色灯光，玻璃窗边摆着几盘面包，门外有积雪。厚涂油画。",
            "A bakery storefront.|Visible bread by a window.|Snow on the ground outside.|An oil painting with warm orange light.",
        ),
        (
            "横贯沙漠的柏油路笔直通向雪山。路边立着一块褪色的红色指示牌。正午强光，电影剧照。",
            "A straight road.|Desert terrain.|Snow-capped mountains ahead.|A red roadside sign.",
        ),
        (
            "俯视屋顶花园，铺着白色碎石的小径弯向长方形池塘，水里有睡莲和锦鲤。清新的水彩画。",
            "Aerial view of a garden.|A winding white path.|A rectangular pond containing lily pads.|Fish visible in the pond.",
        ),
        (
            "古老的火车站台，绿色蒸汽机车冒着白烟。一排暖色吊灯照亮雨后的铁轨，夜晚。",
            "A train at a station.|Green locomotive emitting steam.|Warm hanging lights.|Wet rails at night.",
        ),
        (
            "海边悬崖上矗立一座白色风车，脚下是一片橙色花田，远处海面有帆船。剪纸拼贴风。",
            "White windmill.|An orange flower field.|A sailboat at sea.|Paper cutout or collage style.",
        ),
        (
            "林间小溪上方横着一根长满苔藓的倒木，一只蓝色翠鸟停在上面，浅景深摄影。",
            "A blue bird.|A mossy log.|Bird perched on the log.|Stream in a wooded setting.",
        ),
        (
            "晨光从圆形窗户照进木质阁楼，墙边斜靠着一把旧吉他，地毯上有一只熟睡的猫。",
            "Round window.|Wooden attic with sunlight.|Guitar leaning by a wall.|Sleeping cat on a rug.",
        ),
        (
            "夏日午后的稻田，一条田埂通向一栋蓝顶小屋。天空有巨大的白色积云，远处立着电线杆。动画背景画。",
            "Green or golden rice fields.|A path leading to a blue-roofed house.|Large white clouds.|Utility poles in the distance.",
        ),
        (
            "A tiny observatory with a copper dome on a hill, a spiral of stars overhead, lavender bushes in the foreground. Long exposure night photograph.",
            "A small observatory.|A copper-colored dome.|Curved star trails above.|Lavender-colored plants in front.",
        ),
        (
            "A quiet harbor after fog lifted, a blue cargo crane above stacked shipping containers. A white seagull stands on the railing in front.",
            "A harbor crane.|Blue crane above shipping containers.|A white gull.|The gull stands on a railing.",
        ),
        (
            "Pastel illustration of a greenhouse with a glass roof, hanging baskets of pink flowers and a narrow brick walkway.",
            "A greenhouse with a transparent roof.|Baskets suspended overhead.|Pink flowers.|A brick path.",
        ),
        (
            "A lantern festival by a canal, red paper lanterns crossing overhead, reflections on dark water, a gondola under the lights.",
            "A canal at night.|Red hanging lanterns.|Reflections in water.|A narrow boat on the canal.",
        ),
        (
            "An aerial photograph of a turquoise lagoon, a sandbar shaped like a crescent and a single white speedboat leaving a curved wake.",
            "Aerial view of blue-green water.|A curved sandbar.|A white speedboat.|A wake behind it.",
        ),
        (
            "A snow-covered train winding through a gorge between tall cliffs. Cold morning mist. A steel truss bridge spans a stream below.",
            "A train.|Snow visible.|Tall rocky cliffs.|A steel bridge over water.",
        ),
        (
            "An empty jazz lounge with a red velvet curtain behind a grand piano, a golden saxophone nearby, smoky amber light.",
            "Grand piano.|Red curtain behind the piano.|Saxophone visible.|A warmly lit indoor music venue.",
        ),
        (
            "Watercolor picture of a red barn with a rooster on the roof. A white picket fence crosses the foreground and tall yellow grass grows behind it.",
            "Red barn.|Rooster on the roof.|White fence in the foreground.|Watercolor style with yellow grass.",
        ),
        (
            "A futuristic tram on elevated rails curving around a glass office tower, city lights below and a peach-colored twilight sky.",
            "A tram or train.|Elevated track.|Glass high-rise beside it.|An orange or peach twilight sky.",
        ),
        (
            "Wide interior view of a pottery studio. Sunlight falls on shelves of blue bowls, a clay vessel on a pottery wheel and a stool.",
            "Pottery studio.|Blue bowls on shelving.|Clay pot on a wheel.|A stool visible.",
        ),
    ]
    objects = [
        (
            "一只戴着浅蓝色宽边帽的灰兔，坐在打开的柳条篮里，白色背景，柔软的粉彩插画。",
            "A gray rabbit.|Light blue hat on the rabbit.|Rabbit sitting in a wicker basket.|Soft pastel illustration on white.",
        ),
        (
            "黑色唱片机，红色黑胶唱片放在转盘上，银色唱臂落在唱片边缘。产品摄影。",
            "A record player.|Red vinyl record.|A silver tonearm.|The arm reaches the record.",
        ),
        (
            "一只用透明玻璃吹制的绿色青蛙，身体里有许多小气泡，摆在镜面底座上。",
            "A frog.|Green glass appearance.|Air bubbles visible in the body.|A reflective base.",
        ),
        (
            "一把打开的橘黄色折扇，扇面上画着一座黑色山峰，木质扇骨清晰可见。",
            "An unfolded hand fan.|Orange or golden fan surface.|Black mountain motif on the fan.|Visible wooden ribs.",
        ),
        (
            "复古奶油色拍立得相机，镜头外圈是红色，前方吐出一张方形照片。正面特写。",
            "An instant camera.|Cream body with a red ring around the lens.|A print coming out of the camera.|Straight-on close-up.",
        ),
        (
            "一只白色天鹅形状的陶瓷茶壶，细长脖子构成壶嘴，壶盖有金边。浅蓝背景。",
            "A white swan-shaped vessel.|The neck forms a spout.|A lid with gold trim.|Pale blue background.",
        ),
        (
            "一束淡紫色郁金香，牛皮纸包裹，系着红白相间的细绳，放在木桌上。",
            "Purple tulips.|Brown paper wrapping.|Red and white string.|Bouquet resting on a wooden table.",
        ),
        (
            "一辆银灰色越野车，车顶绑着红色皮划艇。背景为布满碎石的河滩，晴天摄影。",
            "A silver or gray off-road vehicle.|A red kayak.|Kayak mounted on the roof.|Rocky riverbank nearby.",
        ),
        (
            "蓝色搪瓷马克杯有白色圆点，杯子里装满热巧克力，顶上有棉花糖。特写照片。",
            "Blue mug.|White dots on mug.|Brown hot chocolate.|Marshmallows on top.",
        ),
        (
            "一只橘色大章鱼趴在沉船的舵轮上，周围有蓝色小鱼。海底绘本插画。",
            "An orange octopus.|A ship steering wheel.|Octopus on the wheel.|Small blue fish in an underwater scene.",
        ),
        (
            "A porcelain elephant figurine with raised trunk, painted with delicate cobalt flowers, against a neutral studio backdrop.",
            "An elephant figurine.|Raised trunk.|Blue floral decorations.|Pale porcelain surface.",
        ),
        (
            "A macro photograph of a ladybug crawling over the tip of a yellow pencil. A green leaf fills the background.",
            "Ladybug.|Yellow pencil.|Ladybug on the tip of the pencil.|Green leaf in the background.",
        ),
        (
            "A black leather satchel with a round brass clasp and a folded newspaper protruding from its side pocket.",
            "Black leather satchel.|Round brass-colored clasp.|A newspaper.|Newspaper sticks out of the pocket.",
        ),
        (
            "Front view of a red scooter with a cream helmet hanging from the left handlebar, beside a sunlit stone wall.",
            "Red scooter.|Cream helmet.|Helmet hanging from a handlebar.|Stone wall behind it.",
        ),
        (
            "A vintage mint-green rotary telephone. The receiver is off the hook and its coiled cable loops across a pink desktop.",
            "Rotary telephone.|Mint green body.|Receiver off the hook.|A coiled cord on a pink surface.",
        ),
        (
            "An origami crane made from gold foil, one wing dipped into a shallow dark pool. Its reflection is visible.",
            "Folded paper crane.|Gold color.|A wing touching water.|Visible reflection.",
        ),
        (
            "A glass jar filled with tiny paper stars in blue and silver. A checkered fabric cover is tied around its neck.",
            "Transparent jar.|Paper stars inside.|Blue and silver colors on the stars.|Checkered fabric covering the top.",
        ),
        (
            "A brown otter floating on its back with a pink seashell clasped between its paws. Close-up wildlife photo.",
            "Brown otter.|Floating on its back.|A pink shell.|Shell held in paws.",
        ),
        (
            "A backpack shaped like a strawberry, with tiny white seeds, green leaves at the top and red straps. Studio catalog photograph.",
            "A strawberry-shaped backpack.|Small white seed marks.|Green leaves at top.|Red straps.",
        ),
        (
            "An orange tabby wearing oversized round glasses and a navy bow tie, in front of a pale yellow wall. Oil portrait.",
            "Orange tabby cat.|Round glasses on the cat.|Dark blue bow tie.|Yellow background and painted style.",
        ),
    ]
    for key, items in [("scene", scenes), ("object", objects)]:
        for i, (prompt, checks) in enumerate(items):
            add(key, "zh" if i < 10 else "en", prompt, checks)
    counts = [
        (
            "白盘上摆着恰好三块三角形的西瓜，红色果肉带黑籽，俯拍。",
            "Watermelon slices.|Exactly three slices.|Triangular red slices with black seeds.|White plate seen from above.",
        ),
        (
            "米色地毯上有两只趴着的灰猫和一只坐着的白猫。",
            "Exactly two gray cats.|Exactly one white cat.|Gray cats lying and white cat sitting.|Beige rug.",
        ),
        (
            "白色背景下，五个彩色气球系在同一只棕色篮子上。",
            "Balloons present.|Exactly five balloons.|Different colors.|Tied to a single brown basket.",
        ),
        (
            "一排四只黄色小鸭玩具漂在蓝色水面上，玩具之间留有空隙。",
            "Yellow toy ducks.|Exactly four ducks.|Ducks are separated in a row.|Blue water.",
        ),
        (
            "原木桌面上有三只绿色玻璃瓶，每只插着一朵白花。",
            "Exactly three bottles.|All green glass.|One white flower per bottle.|Wooden table.",
        ),
        (
            "六颗红色樱桃围成圆圈，中央放着一枚青柠切片。俯拍，纯白背景。",
            "Red cherries.|Exactly six cherries.|Arranged in a circle.|A slice of lime at the center.",
        ),
        (
            "蓝色餐巾上放有两个牛角包和一杯黑咖啡。窗边自然光摄影。",
            "Exactly two croissants.|One cup.|Black coffee inside cup.|Blue napkin.",
        ),
        (
            "墙上并排挂着三幅黑框画，第一幅画太阳，第二幅画月亮，第三幅画星星。",
            "Exactly three framed pictures.|Black frames.|Sun, moon and stars are all represented.|Sun left, moon center, stars right.",
        ),
        (
            "平面图标，黑色背景，四颗白色五角星围着一个红色圆形。",
            "White stars.|Exactly four stars.|One red circle in their center.|Flat design on black.",
        ),
        (
            "一架红色双翼飞机在蓝天中飞行，留下两道笔直的白烟。",
            "One red aircraft.|Biplane with stacked wings.|Exactly two white trails.|Blue sky.",
        ),
        (
            "Exactly three ceramic teapots arranged from small to large on a shelf, all glazed in blue.",
            "Teapots visible.|Exactly three teapots.|All blue.|Ordered by size on a shelf.",
        ),
        (
            "Five bright red pencils arranged like a fan on white paper, each with a pink eraser.",
            "Red pencils.|Exactly five pencils.|Fan-shaped arrangement.|Pink erasers on white paper.",
        ),
        (
            "A glass of milk between two chocolate chip cookies on a slate tray. No other food.",
            "One glass of milk.|Exactly two chocolate chip cookies.|Milk between cookies.|Dark tray.",
        ),
        (
            "Four sheep with black faces grazing near a single red barn on a green hillside.",
            "Exactly four sheep.|Sheep have black faces.|One red barn.|Green hillside.",
        ),
        (
            "Six blue porcelain plates laid out on a wooden table in two rows of three. Top down.",
            "Blue plates.|Exactly six plates.|Two rows of three.|Wooden table viewed from above.",
        ),
        (
            "Exactly two yellow canoes and one red canoe pulled onto a sandy shore.",
            "Canoes present.|Two yellow canoes.|One red canoe.|On sand by water.",
        ),
        (
            "A pair of brown boots standing upright, with one large sunflower inside each boot.",
            "Two boots.|Brown boots standing upright.|Two sunflowers.|One flower inside each boot.",
        ),
        (
            "An open white jewelry box with three rings in a row and a small mirror in the lid.",
            "White open box.|Exactly three rings.|Rings in one row.|Mirror inside the lid.",
        ),
        (
            "Seven plain white candles of different heights burning against a black background.",
            "White candles.|Exactly seven candles.|Lit flames.|Different heights against black.",
        ),
        (
            "One green pear and two yellow bananas on a red cutting board. A chef’s photograph.",
            "One green pear.|Two bananas.|Bananas are yellow.|Fruit on red cutting board.",
        ),
    ]
    space = [
        (
            "白色的台灯在书堆的右边，红色杯子在书堆的左边。原木书桌。",
            "A stack of books.|A white lamp.|A red cup.|Red cup left, books center, lamp right.",
        ),
        (
            "一棵大树的树枝上蹲着一只猫头鹰，树下停着一辆蓝色摩托车。",
            "An owl.|A tree.|A blue motorcycle.|Owl on a branch above the motorcycle.",
        ),
        (
            "俯拍照片，白色毛巾上，一把黄色梳子位于粉色肥皂正下方。",
            "Yellow comb.|Pink soap.|Comb below soap.|White towel seen from above.",
        ),
        (
            "石头拱门左边是绿色邮筒，右边是红色长椅，背景为花园。",
            "Stone arch.|A green mailbox.|A red bench.|Mailbox left of the arch, bench right.",
        ),
        (
            "小船经过木桥下方，桥上停着一辆橙色自行车，岸边有芦苇。",
            "A boat.|Wooden bridge.|Orange bicycle on the bridge.|Boat under the bridge.",
        ),
        (
            "白色桌面上，紫色花瓶放在橙色收音机前方，遮住它的一小部分。",
            "Purple vase.|Orange radio.|Vase occludes part of radio.|Both on a white surface.",
        ),
        (
            "一只棕熊拿着折叠地图，站在黄色帐篷的右侧，左边有一堆篝火。绘本插画。",
            "Brown bear holding a map.|Yellow tent.|Bear to the right of tent.|A campfire on the left.",
        ),
        (
            "海报风插画，蓝色的月亮在红色帆船的左上方，黑色的鱼在船的下方。",
            "A blue moon.|A red sailboat.|Moon upper left of boat.|A black fish below the boat.",
        ),
        (
            "从正面看，一个透明鱼缸放在木柜正中央，鱼缸左边是仙人球，右边是小闹钟。",
            "A clear fish tank.|Cactus.|Alarm clock.|Cactus left, tank center, clock right.",
        ),
        (
            "近景，绿色杯垫压在玻璃水杯下方，橘色汤匙靠在杯子右边。",
            "A drinking glass.|A green coaster.|Glass on the coaster.|Orange spoon on the right.",
        ),
        (
            "Front view of a brass trumpet to the left of a blue drum. A violin stands to the right of the drum.",
            "Brass trumpet.|Blue drum.|Violin.|Trumpet left, drum middle, violin right.",
        ),
        (
            "An orange cat sleeping under a white wooden chair. A yellow bird is perched on the chair back.",
            "An orange cat.|White chair.|The cat is under the chair.|Yellow bird on the chair back.",
        ),
        (
            "A tiny wooden cabin in front of a massive waterfall. A narrow bridge lies to the left of the cabin.",
            "Wooden cabin.|Large waterfall.|Cabin in front of waterfall.|Bridge on its left.",
        ),
        (
            "Overhead view of an open red book, a fountain pen above it and a brass compass below.",
            "Red book.|A pen above the book.|A brass compass below the book.|Book is open in overhead view.",
        ),
        (
            "A dark blue bicycle leaning against the right side of a bright yellow door, a clay pot on the left side.",
            "A yellow door.|Dark blue bicycle.|Bicycle to the right of the door.|Clay pot to the left.",
        ),
        (
            "A silver coffee pot between a striped cup on the left and a stack of plates on the right.",
            "Silver coffee pot.|Striped cup.|Stack of plates.|Cup left, coffee pot middle, plates right.",
        ),
        (
            "An orange butterfly hovering directly above a white daisy. A green beetle sits on the leaf below.",
            "Orange butterfly.|White daisy.|Butterfly hovering above the flower.|Green beetle below it.",
        ),
        (
            "A plush green dragon peeking from behind a red suitcase. The suitcase hides the lower half of the dragon.",
            "A green toy dragon.|A red suitcase.|The dragon is behind the suitcase.|The suitcase obscures the lower body of the dragon.",
        ),
        (
            "A slice of lemon inside a glass of iced tea. A small honey jar on the right. Top view on gray stone.",
            "Glass of iced tea.|Lemon slice inside glass.|Jar of honey on the right.|Overhead composition on gray stone.",
        ),
        (
            "A porcelain rabbit sitting on a stack of pink books to the left of a golden candlestick.",
            "Porcelain rabbit.|Pink books.|Rabbit on top of the books.|Gold candlestick on the right.",
        ),
    ]
    for key, items in [("count", counts), ("space", space)]:
        for i, (prompt, checks) in enumerate(items):
            add(key, "zh" if i < 10 else "en", prompt, checks)
    signs = [
        (
            "白色搪瓷门牌，正中用蓝色大字横排写着「山水巷」。正面特写。",
            "山水巷",
            "Blue lettering.|Single horizontal line.|White plaque.",
        ),
        (
            "咖啡店外的黑板上有白粉笔写的「午后时光」，角上画着一杯咖啡。",
            "午后时光",
            "White chalk lettering.|Dark board.|A drawing of a coffee cup.",
        ),
        (
            "一块原木色牌子，上面只用黑墨写着两个字「归舟」，挂在粗绳上。",
            "归舟",
            "Black writing.|A wooden sign.|Sign suspended from rope.",
        ),
        (
            "正面拍摄一家小吃店，门头红底白字，从左到右写着「海棠面馆」。",
            "海棠面馆",
            "White letters.|Red sign.|Front view of a food shop.",
        ),
        (
            "圆形红色贴纸中间印有黄色大字「好运」，外沿一圈细白边。",
            "好运",
            "Yellow lettering.|Round red sticker.|Thin white border.",
        ),
        (
            "一张米黄色音乐会门票，深蓝色标题「星光之夜」，右侧有条形码。",
            "星光之夜",
            "Navy text.|Cream ticket.|Barcode on right.",
        ),
        (
            "书店玻璃橱窗上贴着橙色的中文「今日新书」，后面是整齐的书架。",
            "今日新书",
            "Orange letters.|Lettering on a window.|Bookshelves behind glass.",
        ),
        (
            "淡绿色书封中央印着白字「微雨」，下方一把折伞的简笔画。",
            "微雨",
            "White text.|Pale green book cover.|Umbrella illustration below text.",
        ),
        (
            "蓝底白字的公路路牌，只写着「东港码头」，一根银色立柱支撑。",
            "东港码头",
            "White letters.|Blue road sign.|A single pole supports the sign.",
        ),
        (
            "奶白色帆布袋正面印着「慢慢走」，字是绿色的，字的上方有一片小叶子。",
            "慢慢走",
            "Green lettering.|Cream fabric bag.|Small leaf above text.",
        ),
        (
            'A vintage black shop sign reading "GOLDEN HOUR" in gold serif capitals with a narrow gold frame.',
            "GOLDEN HOUR",
            "Gold uppercase letters.|Black sign.|Narrow gold border.",
        ),
        (
            'A white ceramic mug printed with the word "WANDER" in blue, a tiny blue star underneath.',
            "WANDER",
            "Blue uppercase lettering.|White ceramic mug.|Blue star below text.",
        ),
        (
            'A yellow tent with a brown wooden plaque that says "CAMP 27" in bold white letters.',
            "CAMP 27",
            "Bold white lettering.|Brown wooden plaque.|Yellow tent visible.",
        ),
        (
            'Close up of a green neon sign reading "OPEN LATE" in a single line against a brick wall at night.',
            "OPEN LATE",
            "Green neon letters.|Single horizontal line.|Brick wall behind the sign.",
        ),
        (
            'A rectangular red baggage tag with the exact text "NORTH AIR" in white capitals, attached to a black suitcase.',
            "NORTH AIR",
            "White capital letters.|Red luggage tag.|Attached to black luggage.",
        ),
        (
            'A pale pink bakery box labeled "PLUM" in dark brown block letters, tied with a white ribbon.',
            "PLUM",
            "Brown block lettering.|Pale pink box.|A white ribbon visible.",
        ),
        (
            'Red letters spelling "BAY VIEW" above a white arched doorway, with two wall lamps.',
            "BAY VIEW",
            "Red letters.|A white arch below text.|Two wall lights.",
        ),
        (
            'An orange book cover. The only text is "ROCKET" in white capitals, in one line above a small black spaceship.',
            "ROCKET",
            "White letters.|Orange cover.|A black spacecraft below text.",
        ),
        (
            'A black-and-white sticker with the text "FRESH INK" and a tiny fountain pen silhouette on the right.',
            "FRESH INK",
            "Black and white design.|Sticker.|A pen drawing on the right.",
        ),
        (
            'A turquoise postcard with centered cream text "HELLO SEA", a thin wave motif along its bottom edge.',
            "HELLO SEA",
            "Cream lettering.|Turquoise card.|Wave design along the bottom.",
        ),
    ]
    for i, (prompt, title, items) in enumerate(signs):
        add(
            "text",
            "zh" if i < 10 else "en",
            prompt,
            "The requested lettering is exact.|" + items,
            title,
        )
    layouts = [
        (
            "月升",
            "黑色",
            "白色",
            "金色月牙",
            "White letters|A gold crescent moon|Black background",
        ),
        (
            "暖橙",
            "米白色",
            "橙色",
            "一只橙色水壶",
            "Orange letters|An orange kettle|Cream background",
        ),
        (
            "山林",
            "浅灰色",
            "墨绿色",
            "一棵绿色松树",
            "Dark green letters|A green pine tree|Light gray background",
        ),
        (
            "晨跑",
            "白色",
            "蓝色",
            "一只蓝色跑鞋",
            "Blue letters|A blue running shoe|White background",
        ),
        (
            "麦香",
            "棕色",
            "米黄色",
            "金色麦穗",
            "Cream letters|A golden ear of wheat|Brown background",
        ),
        (
            "春茶",
            "浅绿色",
            "深绿色",
            "一只白色茶杯",
            "Dark green letters|A white teacup|Light green background",
        ),
        (
            "海风",
            "浅蓝色",
            "白色",
            "一艘红色帆船",
            "White letters|A red sailboat|Pale blue background",
        ),
        (
            "雪原",
            "深蓝色",
            "白色",
            "一座白色山峰",
            "White letters|A white mountain|Dark blue background",
        ),
        (
            "飞鸟",
            "黄色",
            "黑色",
            "一只黑色飞鸟",
            "Black letters|A black bird|Yellow background",
        ),
        (
            "新年",
            "红色",
            "金色",
            "一个金色灯笼",
            "Gold letters|A gold lantern|Red background",
        ),
        (
            "PEBBLE",
            "white",
            "gray",
            "a smooth gray stone",
            "Gray letters|A gray stone|White background",
        ),
        (
            "IVY",
            "ivory",
            "green",
            "one green ivy leaf",
            "Green letters|A green leaf|Ivory background",
        ),
        (
            "MOON DUST",
            "black",
            "white",
            "a silver moon",
            "White letters|A silver moon|Black background",
        ),
        (
            "BERRY",
            "pink",
            "red",
            "a red raspberry",
            "Red letters|A red raspberry|Pink background",
        ),
        (
            "JAZZ",
            "dark blue",
            "yellow",
            "a gold trumpet",
            "Yellow letters|A gold trumpet|Dark blue background",
        ),
        (
            "SUMMIT",
            "light blue",
            "navy",
            "a snowy mountain",
            "Navy letters|A snowy mountain|Light blue background",
        ),
        (
            "GLOW",
            "dark gray",
            "orange",
            "a glowing light bulb",
            "Orange letters|A glowing bulb|Dark gray background",
        ),
        (
            "CLOUD NINE",
            "blue",
            "white",
            "a single fluffy white cloud",
            "White letters|A white cloud|Blue background",
        ),
        (
            "EARTH",
            "cream",
            "green",
            "a blue globe",
            "Green letters|A blue globe|Cream background",
        ),
        (
            "RUBY",
            "white",
            "red",
            "a red gemstone",
            "Red letters|A red gemstone|White background",
        ),
    ]
    for i, (word, bg, fg, obj, desc) in enumerate(layouts):
        above = i % 2 == 0
        zh = i < 10
        place = ("上方" if above else "下方") if zh else ("above" if above else "below")
        summary = (
            f"极简海报，{bg}背景，标题「{word}」在{obj}的{place}。"
            if zh
            else f'Minimal poster on a {bg} background. Title "{word}" {place} {obj}.'
        )
        x = 6 * ((i % 5) - 2)
        box = (
            [-216, -216 + x, -105, 216 + x] if above else [106, -210 + x, 219, 210 + x]
        )
        shape = [-65, -142, 203, 142] if above else [-205, -145, 69, 145]
        text = poster(
            word,
            summary,
            obj,
            box,
            shape,
            fg + ("大字，横排" if zh else " uppercase letters, single line"),
        )
        color, object_check, bg_check = desc.split("|")
        rel = "above" if above else "below"
        add(
            "layout",
            "zh" if zh else "en",
            text,
            f"The requested title is exact.|{color} {rel} the main graphic.|{object_check}.|{bg_check}.",
            word,
        )
    for i, r in enumerate(out):
        if i != int(r["id"][1:]) or len(r["checks"]) != 4:
            raise ValueError("invalid benchmark ordering")
    c = Counter((k["lang"], k["category"]) for k in out)
    if (
        len(c) != 12
        or set(c.values()) != {10}
        or len({r["prompt"] for r in out}) != 120
    ):
        raise ValueError(c)
    return out
