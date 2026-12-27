"""Locked bilingual acceptance B. One model chosen on development data, one prior model and one reference."""

from collections import Counter

from moss_h4_prompts import poster


def heldout():
    out = []

    def add(cat, lang, text, checks, label=""):
        statements = checks.split("|")
        if len(statements) != 4 or not all(statements):
            raise ValueError((text, checks))
        out.append(
            dict(
                id=f"b{len(out):03d}",
                category=cat,
                lang=lang,
                prompt=text,
                checks=statements,
                text=label,
            )
        )

    def group(cat, zh, en):
        for lang, text in [("zh", zh), ("en", en)]:
            lines = text.strip().splitlines()
            if len(lines) != 12:
                raise ValueError((cat, lang, len(lines)))
            for row in lines:
                prompt, checks = row.split("|", 1)
                add(cat, lang, prompt, checks)

    group(
        "scene",
        """
冬夜的海边小镇，一座红白相间的灯塔把光束投向海面。近处岩石覆盖积雪，水彩画。|A lighthouse.|Red and white stripes.|A beam of light over water at night.|Snow-covered coastal rocks in watercolor style.
天气晴朗，竹林里有一间木头茶室。石阶通向敞开的门，门前挂着一对红灯笼。|A wooden building in bamboo woods.|Stone steps leading to the entrance.|An open doorway.|Two red lanterns near the entrance.
黄昏的高架桥下，一列红色轻轨从头顶经过，远处的玻璃高楼映出落日。广角城市摄影。|Elevated railway.|Red train overhead.|Glass towers in the distance.|Sunset light on the buildings.
俯瞰山谷中的梯田，弯曲的田埂把水面分成一层一层，晨雾中有一座黑瓦小屋。|Terraced fields.|Curving banks separate water-filled terraces.|A small dark-roofed house.|Misty overhead view.
沙滩上只剩一把黄色遮阳伞和一张蓝白条纹躺椅，海面远方可见白色游轮。复古明信片。|A yellow beach umbrella.|Blue and white striped lounge chair.|White ship in the distance.|Beach with a retro postcard style.
阳光透过彩色玻璃照在大图书馆的木质长桌上，桌上打开着一本厚书，两边是高大的书架。|Colored glass windows.|A long wooden table.|An open thick book on the table.|Tall shelves of books.
一片开花的梨园，白色花朵簇拥着一条泥土小路，小路尽头有一辆红色拖拉机。春日写实摄影。|An orchard in bloom.|White blossoms.|A dirt path between trees.|Red tractor along the path.
街角的露天花摊上摆满向日葵和紫色小花，摊主撑起了绿色棚布，旁边停着一辆白色小货车。|Outdoor flower stall.|Sunflowers and purple flowers.|Green canopy.|A white van or small truck.
画面从水下朝上看，金色阳光穿过蓝绿色的海水，三条银色小鱼游过一丛红珊瑚。|Underwater perspective.|Sunlight passing through turquoise water.|Three silvery fish.|Red coral.
秋天的银杏大道，两边满是金黄色树叶，一名穿深蓝外套的成年人背对镜头走向远处。长焦照片。|An avenue lined with trees.|Golden yellow leaves.|A person wearing a dark blue coat.|The person is walking away from the viewer.
圆形天窗下的室内游泳池。天花板是白色拱顶，蓝色水面倒映着圆窗，池边有一把金属梯。|Indoor swimming pool.|Round skylight in a white ceiling.|Reflection on blue water.|Metal pool ladder.
积雪覆盖的小码头边停着一艘红色独木舟，灰色湖面上漂着雾，远处是一排针叶树。安静的油画。|Red canoe.|A snow-covered dock.|Mist over the lake.|A painted row of conifers in the distance.
""",
        """
A misty morning in a sunflower field. A blue hot air balloon floats above the flowers, with a white farmhouse on the horizon. Realistic photograph.|A field of sunflowers.|A blue hot air balloon.|Balloon above the field.|White farmhouse in the distance.
Inside an old clockmaker’s shop, sunlight pours through a tall window onto a wooden workbench covered with brass gears. A large wall clock hangs overhead.|A large clock on the wall.|Brass gears on a bench.|Wooden workbench.|Daylight entering through a tall window.
A red cable car passes over a deep forest valley, with jagged peaks in the distance and a winding river far below. A travel poster in flat colors.|Red cable car.|Forested valley.|Winding river below.|Distant mountain peaks in poster style.
A moonlit canyon with a white suspension bridge between red cliffs. A glowing campsite can be seen on the canyon floor.|A suspension bridge.|Red cliffs on both sides.|Moon in the night sky.|A lighted campsite below the bridge.
A wide photo of a quiet ferry terminal at dawn. A blue and white ferry is docked, and a row of wooden benches faces the water.|A ferry moored near a terminal.|Blue and white boat.|Wooden benches.|Dawn light over water.
A bright attic painting studio with an unfinished portrait on a wooden easel, a glass jar of brushes and a sloping roof with windows.|A portrait on an easel.|Jar with paintbrushes.|Slanted ceiling with windows.|Bright interior of an art studio.
Tropical birds fly over the ruins of a stone temple in dense green jungle. A huge tree has roots wrapped around an ancient arch. Cinematic daylight.|Stone ruins in a green forest.|An archway.|Tree roots covering the ruins.|Birds in flight.
A lavender field in southern France, rows receding toward a little stone church with a bell tower. A white cloud casts a shadow across the field.|Purple flower rows.|Stone church.|Bell tower.|Shadow and cloud visible.
A blue fishing net hangs over the side of a weathered wooden dinghy. Pebbles and orange starfish are visible in shallow clear water beside it.|Wooden dinghy.|Blue net on the boat.|Pebbles in clear water.|Orange starfish.
An underground station with a curved tiled ceiling. A bright yellow train approaches, its headlights reflected in the dark wet platform.|Curved station ceiling.|Yellow train.|Lit headlights.|Reflections on the platform.
A small red tent beside a mountain stream, warm light glowing through the fabric. The Milky Way is visible above a silhouetted ridge.|A red tent.|Warm light inside the tent.|A stream nearby.|Starry sky above a dark ridge.
A bright seaside boardwalk after a storm. A Ferris wheel rises above pastel kiosks, and a rainbow arcs over the ocean.|Ferris wheel.|Pastel kiosks on a boardwalk.|Rainbow.|Ocean behind the scene.
""",
    )
    group(
        "object",
        """
一只白色羊驼，头戴橙色针织帽，嘴里叼着一朵小黄花，近景摄影。|A white alpaca.|An orange knitted hat.|A yellow flower.|Flower held in the animal's mouth.
侧面拍摄一只红色木制摇马，蓝色马鞍，白色鬃毛。背景是浅灰的墙壁。|A rocking horse.|Red wooden body.|Blue saddle.|White mane.
一架折叠起来的黑色老式相机，镜头外圈是黄铜，旁边放一卷棕色胶卷。白底商品摄影。|A vintage folding camera.|Black camera body.|Brass lens rim.|Roll of film beside the camera.
粉红色搪瓷浇水壶，壶身画着几朵白色小花，长长的壶嘴上停着一只瓢虫。|A watering can.|Pink body.|White flower motifs.|A ladybug on the spout.
一只灰色浣熊站在浅水中，两只前爪捧着红苹果。傍晚的野生动物照片。|A raccoon.|Standing in shallow water.|Red apple.|Apple held between the front paws.
一个透明八音盒，里面站着一只陶瓷白兔，底座为深绿色，侧面有金色发条钥匙。|A transparent music box.|A white rabbit inside.|Dark green base.|Gold winding key on the side.
浅蓝背景上一只金黄色机械螃蟹，蟹钳由银色扳手组成，背上露出齿轮。微缩模型。|Mechanical crab.|Gold body.|Silver wrench-like claws.|Gears on its back.
深棕色木制大提琴平放在红丝绒上，琴弓沿琴身斜放，琴头有一朵黄色玫瑰。|A cello.|Red velvet surface.|Bow diagonally across the instrument.|Yellow rose by the neck or scroll.
白底上一把撑开的透明雨伞，伞面有彩虹色圆点，弯曲的手柄是橙色。|Open umbrella.|Transparent canopy.|Multicolored dots on the canopy.|Curved orange handle.
手工编织的蓝色手提袋，提手上系着粉色蝴蝶结，袋口露出一根法棍面包。|A woven blue bag.|Pink bow.|Bow tied near a handle.|Baguette protrudes from the bag.
红色窗台上有一盆仙人掌。仙人掌开着一朵白花，浅黄色花盆上画有蓝色波浪线。|A potted cactus.|A white flower on the cactus.|Pale yellow pot.|Blue wavy pattern on the pot.
一只戴着紫色领结的柯基犬坐在打开的绿色旅行箱里，身旁有一个条纹玩具球。|A corgi.|Purple bow tie on the dog.|Dog sitting in a green suitcase.|Striped ball beside the dog.
""",
        """
A small handmade robot built from tin cans, with round green eyes, an antenna topped by a red ball and two spring arms. White background.|A tin robot.|Round green eyes.|Red ball at the end of an antenna.|Two spring-like arms.
Close-up of a black raven holding a silver coin in its beak, perched on a broken fence with a snowy meadow behind it.|A black raven.|Silver coin in the beak.|Perched on a fence.|Snowy landscape.
A rust-red telescope with a silver eyepiece standing on a wooden tripod. A folded star chart lies at its feet.|A telescope.|Red body with a silver eyepiece.|Wooden tripod.|A chart at the base.
A blue leather roller skate with yellow laces and orange wheels, viewed from the side on a white studio floor.|A roller skate.|Blue upper.|Yellow laces.|Orange wheels.
A glass perfume bottle in the shape of a pear, filled with pale green liquid and capped by a tiny gold leaf.|A perfume bottle.|Pear-shaped silhouette.|Green liquid visible.|Gold leaf cap.
A yellow chameleon with blue spots curled around a thin tree branch, its long tail in a spiral. Wildlife photograph.|A chameleon.|Yellow skin with blue spots.|Clinging to a branch.|Tail curled into a spiral.
A polished copper kettle with a dark wooden handle. A thin plume of steam rises from the spout against a deep blue tile wall.|Copper kettle.|Dark wooden handle.|Steam emerging from the spout.|Blue tiled wall behind it.
A wooden toy airplane with navy wings and a bright red propeller rests on top of a folded paper map.|Toy airplane.|Blue wings.|Red propeller.|A paper map underneath.
An old-fashioned lighthouse-shaped birdhouse painted white with two red bands. A sparrow is looking out through the round opening.|Lighthouse-shaped birdhouse.|White with red bands.|A round hole.|A bird peeking through it.
A silver teaspoon is bent into a heart shape and rests on a square piece of dark chocolate, on a white saucer.|Silver spoon.|A heart shape in the spoon.|Dark chocolate square.|White saucer underneath.
Close-up of a green tree frog sheltering beneath a small orange mushroom, droplets of rain on the cap. Macro photo.|A green frog.|Orange mushroom.|Frog under the cap.|Water droplets on the mushroom.
A purple velvet armchair with carved golden legs. A folded yellow blanket hangs over one arm, with a pair of slippers on the floor.|Purple armchair.|Gold legs.|Yellow blanket over an armrest.|Slippers on the floor.
""",
    )
    group(
        "count",
        """
俯视白色餐桌，恰好三只蓝边瓷盘，每只盘子上放着一个煎蛋。|Three plates.|Blue rim on each plate.|Three fried eggs.|One egg per plate.
五支彩色蜡笔从左到右整齐排成一排，其中只有两支是红色，背景为浅灰色。|Five crayons.|Exactly two red crayons.|Crayons form a single row.|Light gray background.
两只棕色长颈鹿和一只斑马并肩站在金色草原上，画面没有其他动物。|Exactly two giraffes.|Exactly one zebra.|The animals are side by side.|Golden grassland.
深蓝色夜空中挂着一轮弯月，月亮下方悬着四颗黄色五角星，剪纸风格。|One crescent moon.|Exactly four stars.|Yellow stars below the moon.|Deep blue paper cutout sky.
绿色丝绒盒里正好放着两只银色手镯和一枚金戒指。特写。|Two bracelets.|Silver bracelets.|One gold ring.|Green velvet box.
六只黄色柠檬在深色木桌上组成一个三角形，俯拍，没有盘子。|Exactly six lemons.|Yellow fruit.|Triangular arrangement.|Dark wooden surface without a plate.
三只白色纸船浮在蓝色水面上，只有中间那一只插着红色小旗。|Three paper boats.|White boats on blue water.|One red flag.|Only the middle boat has a flag.
白色墙面并排挂着四把钥匙，每把钥匙下方都有一个黑色的小圆点。|Four keys.|Keys in one row.|A black dot below each key.|Plain white wall.
窗台上有两盆开花的植物，左边一盆开了三朵红花，右边一盆开了两朵白花。|Two potted plants.|Three red flowers on the left.|Two white flowers on the right.|Plants are on a windowsill.
蓝色托盘上整齐放着三个绿色网球和两个白色羽毛球。|Three green tennis balls.|Two white shuttlecocks.|Blue tray.|All objects on the tray.
七片橙色枫叶散落在一张白纸上，所有叶子完整可见，没有互相重叠。|Orange maple leaves.|Exactly seven leaves.|Leaves do not overlap.|White paper underneath.
一只大象带着两头小象沿河岸排队行走，夕阳剪影，画面只有这三头象。|One large elephant.|Two small elephants.|Elephants walking in a line.|Sunset silhouettes by water.
""",
        """
A straight-on view of exactly three light bulbs hanging at different heights. Only the center bulb is lit. Dark gray background.|Exactly three bulbs.|Only one bulb lit.|Middle bulb is lit.|Bulbs hang at different heights.
Four orange goldfish circling one black stone in a clear glass bowl, seen from above.|Four goldfish.|The fish are orange.|One black stone.|Glass bowl seen from above.
A blue plate holds two chocolate doughnuts and one pink doughnut. All three are separate and have holes in the middle.|Two chocolate doughnuts.|One pink doughnut.|Blue plate.|Three separated rings.
Five white geese walking in single file behind a small red tractor. Green farm field.|White geese.|Exactly five geese.|A red tractor.|Geese follow the tractor in a line.
Exactly six black domino tiles standing upright in a row on a wooden tabletop. White dots are visible on every tile.|Six domino tiles.|Black with white dots.|All tiles upright.|One row on a wooden surface.
An open carton on a kitchen counter contains four brown eggs and two white eggs.|Open carton.|Four brown eggs.|Two white eggs.|Carton on a kitchen surface.
Two red toy cars and three blue toy cars in separate rows on a cream background. Aerial photograph.|Two red cars.|Three blue cars.|Separate rows by color.|Cream background seen from above.
A tall birthday cake with seven slim pink candles in a ring. All seven candles are burning.|Birthday cake.|Seven pink candles.|Candles arranged in a ring.|Lit flames on the candles.
Exactly three striped cushions on a mustard yellow sofa, with one large round clock hanging above it.|Three cushions.|Striped cushions.|Mustard yellow sofa.|One round clock above the sofa.
Two small sailboats, each with a single white sail, on opposite sides of a red buoy in a calm lake.|Two sailboats.|One white sail per boat.|One red buoy.|A boat on each side of the buoy.
A top-down view of one open notebook with exactly four colored paper clips along the top edge of its left page.|An open notebook.|Four paper clips.|Clips along the top edge.|Clips on the left page.
A shelf of three ceramic owls. The one in the center is white and the two outside are black.|Three owl figurines.|White owl in the middle.|Two black owls.|Figurines on a shelf.
""",
    )
    group(
        "space",
        """
白色背景，蓝色玩具卡车的左边是一只黄色小熊，右边是红色皮球。|Blue truck.|Yellow teddy bear.|Red ball.|Bear left of truck and ball right of truck.
石头台阶上，一只灰猫蹲在橘猫的正上方，两只猫都面向镜头。|Gray cat.|Orange cat.|Gray cat above the orange cat.|Both face the viewer on steps.
一把撑开的红伞位于绿色长椅的上方，长椅下放着一双白色雨靴。|Red umbrella.|Green bench.|Umbrella above the bench.|White boots below the bench.
俯拍厨房台面，一只银色叉子在白色盘子左边，木勺在盘子右边。|White plate.|Silver fork.|Wooden spoon.|Fork left of plate and spoon right.
黑色打字机放在圆形挂钟的正下方，左侧有一盏点亮的台灯。|Black typewriter.|Round clock.|Clock above the typewriter.|A lit lamp on the left.
一艘黄色小艇在灯塔左下方，灯塔的右上方飞着一只白色海鸥，晴朗的海岸风景。|Lighthouse.|A yellow boat.|Boat lower left of the lighthouse.|White gull upper right of lighthouse.
一个青色闹钟在两摞书的中间，左侧的书比右侧那摞高很多。|An alarm clock.|Two stacks of books.|Clock between both stacks.|Left stack is taller.
棕色木门前坐着一只黑白边牧。狗的左侧有红色水桶，右侧有黄色足球。|Black and white dog.|Wooden door behind dog.|Red bucket to the dog's left from the viewer's perspective.|Yellow ball to the viewer's right of the dog.
浅色桌面上，一个玻璃罩扣住一朵红玫瑰，罩子外侧的右边放着一个小沙漏。|Glass dome.|Red rose inside the dome.|Hourglass.|Hourglass outside on the right.
一棵开花的树后露出一栋黄色小屋的一半，红色邮箱在树干前面。|Flowering tree.|Yellow house.|House partially hidden behind the tree.|Red mailbox in front of the trunk.
红色的方形积木上面是较小的蓝色圆球，旁边放着一个黄色锥体。|Red cube.|Blue ball.|Ball rests on cube.|Yellow cone beside them.
简洁静物照，橙色茶壶在画面右侧，绿色高脚杯在左侧，中间是一小碟白糖。|Orange teapot.|Green stemmed glass.|A saucer of sugar.|Glass left, saucer center, teapot right.
""",
        """
A wooden chair between a tall leafy plant on the left and a floor lamp on the right. The lamp has a red shade.|Wooden chair.|Leafy plant.|Lamp with red shade.|Plant left, chair center, lamp right.
A small yellow bird is perched on top of a red mailbox. A brown dog is sleeping beneath the mailbox.|Red mailbox.|Yellow bird.|Bird on top of the mailbox.|Dog lying below it.
A purple violin hangs to the right of a golden trumpet, and a little drum sits on the floor beneath them.|Purple violin.|Gold trumpet.|Violin right of trumpet.|Drum beneath both instruments.
Overhead still life of a black camera above an open blue passport, with a silver pen along the left edge of the passport.|Black camera.|Open blue passport.|Camera above the passport.|Silver pen on left side of passport.
A gray stone arch frames a distant white castle. A red canoe drifts in the foreground on a lake.|Stone arch.|White castle.|Castle visible through arch.|Red canoe in the foreground.
A black kitten hides behind a blue flowerpot, with only its head and front paws visible above the rim.|Black kitten.|Blue pot.|Kitten's body hidden behind pot.|Head and paws visible over the rim.
An orange book standing upright to the left of a blue glass bottle. A small green apple lies in front of the bottle.|Orange book.|Blue bottle.|Book left of the bottle.|Green apple in front of bottle.
A red kite above a white sailboat. A dark dolphin jumps out of the water to the boat’s left.|Red kite.|White sailboat.|Kite above boat.|Dolphin jumping left of sailboat.
Flat vector drawing of a white triangle inside a blue circle, with a red star below the circle. Pale pink background.|White triangle.|Blue circle.|Triangle inside circle.|Red star below circle.
A green suitcase rests on a luggage rack above a red train seat. A folded yellow coat is on the seat.|Green suitcase.|Red train seat.|Suitcase on the rack above the seat.|Yellow coat on the seat.
A silver watering can stands to the right of a terracotta pot. A small brown sparrow sits on the handle of the watering can.|Silver watering can.|Terracotta pot.|Watering can to the right of the pot.|Sparrow on watering can handle.
A toy dinosaur stands on a stack of three books, with a small astronaut figure on the right side at floor level.|Toy dinosaur.|Three books stacked.|Dinosaur on top of the books.|Astronaut to the right at floor level.
""",
    )
    signs = """
清晨的小店正门挂着白底深蓝色招牌，正中是「清河早市」，单行，无其他文字。|清河早市|Blue lettering on a white sign.|Horizontal line above a shop entrance.|No other visible writing anywhere.
一枚木制圆章，中心用红色篆刻字体写着「平安」，四周刻着细小的梅花。|平安|Red characters.|Circular wooden seal.|Small blossom motifs.
黑色陶瓷杯上只印着白字「一口茶」，文字旁边画了一枚小叶子。|一口茶|White characters on a black mug.|Small leaf next to the text.|No other visible writing anywhere.
绿色书签上用米白色字体竖排写着「随风」，书签顶端系着金色流苏。|随风|Cream letters in a vertical line.|Green bookmark.|Golden tassel at the top.
纸质月历的顶部印着「五月晴」，字为深绿色，字的左边画了一个黄色小太阳。|五月晴|Dark green lettering.|Paper calendar.|Yellow sun to the left of the letters.
一张蓝色唱片封面，只有白色标题「晚潮」，下方有一条银色声波。|晚潮|White text on a blue cover.|Silver waveform below lettering.|No other visible writing anywhere.
街边的黄色灯箱，上面黑色粗体横排写着「夜间巴士」，灯箱左边有黑色巴士图标。|夜间巴士|Black lettering.|Yellow illuminated sign.|Bus icon left of lettering.
浅粉色礼盒的盖子上用金色大字写着「花与诗」，盒子上缠着淡紫色丝带。|花与诗|Gold letters.|Pink box.|Purple ribbon on the box.
正面拍摄一块蓝色长方形站牌，上面只有「西湖桥」三个醒目的白色大字。|西湖桥|White lettering.|Rectangular blue sign.|No other visible writing anywhere.
手绘明信片，画着一座雪山，山的上方用黑色手写字标着「出发」。|出发|Black handwritten letters.|Snowy mountain.|Letters above mountain.
一盏红色圆灯笼，正面竖排金字「新春」，下方垂着黄色穗子。|新春|Vertical gold letters.|Red lantern.|Yellow tassel below lantern.
米色画册的封面是黄昏的大桥，下方的白字标题写着「远方来信」。|远方来信|A bridge at sunset.|White lettering.|Title below the bridge.
A pale yellow enamel bread bin labeled "BRUNCH" in forest green capitals, no additional writing. Front view.|BRUNCH|Dark green capital letters.|Yellow bread bin.|No other visible writing anywhere.
A black concert ticket with red lettering that reads "BASS LINE". A small silver musical note at the right edge.|BASS LINE|Red capitals.|Black ticket.|Silver note on the right.
An old wooden arrow points to the right. The sole text on the wood reads "FARM 12" in white block letters.|FARM 12|White lettering.|Wooden arrow pointing right.|No other visible writing anywhere.
A dark navy book with gold embossed title "WILD SKY" above a white drawing of a soaring eagle.|WILD SKY|Gold letters.|Navy book cover.|White eagle below the title.
A circular green patch with the word "TREK" in cream thread and a small embroidered tent below.|TREK|Cream letters.|Round green patch.|Tent below text.
A black storefront window with a hot pink neon tube spelling "SODA POP" on one line. No other words.|SODA POP|Pink neon letters.|Single line on a dark window.|No other visible writing anywhere.
A white tote bag printed with "MANGO" in orange capitals and a little green leaf to the left.|MANGO|Orange capital letters.|White tote bag.|Small green leaf to the left.
A blue rectangular luggage label with white text "GATE 6" attached to a leather handle. No other text.|GATE 6|White lettering.|Blue tag on a leather handle.|No other visible writing anywhere.
A bright orange metal sign screwed to a gray stone wall. It reads "SLOW DOWN" in black uppercase letters across two lines.|SLOW DOWN|Two lines of black capitals.|Orange sign.|Gray stone wall behind sign.
On a red matchbox the words "SPARK CLUB" appear in yellow, with a simple illustration of a burning match at the bottom.|SPARK CLUB|Yellow letters.|Red matchbox.|Burning match below text.
A mint green tea tin with a black handwritten label "JASMINE". The lid is made of silver metal.|JASMINE|Black script lettering.|Mint green tea tin.|Silver lid.
A white travel postcard with turquoise text "AZURE BAY" across the top and two little sailboats beneath it.|AZURE BAY|Turquoise headline.|White postcard.|Two sailboats below the text.
""".strip().splitlines()
    for i, line in enumerate(signs):
        prompt, name, rest = line.split("|", 2)
        add(
            "text",
            "zh" if i < 12 else "en",
            prompt,
            "Exact main inscription.|" + rest,
            name,
        )
    layouts = """
月兔|深紫色|白色|一只白色兔子|Dark purple background.|White|a white rabbit
青果|浅灰色|绿色|一只绿色苹果|Light gray background.|Green|a green apple
秋游|浅黄色|棕色|一顶棕色草帽|Pale yellow background.|Brown|a straw hat
夜灯|藏蓝色|金色|一只亮着的台灯|Navy background.|Gold|a lit desk lamp
纸船|淡蓝色|黑色|一只白色纸船|Pale blue background.|Black|a white paper boat
山路|白色|红色|一双红色登山鞋|White background.|Red|red hiking boots
雨后|浅绿色|蓝色|一把蓝色雨伞|Pale green background.|Blue|a blue umbrella
梦境|黑色|紫色|一个紫色气球|Black background.|Purple|a purple balloon
竹影|米白色|墨绿色|一枝竹子|Cream background.|Dark green|a bamboo branch
暖冬|暗红色|白色|一顶白色毛线帽|Dark red background.|White|a white knit hat
飞行|灰色|黄色|一架黄色小飞机|Gray background.|Yellow|a yellow airplane
初夏|米色|墨绿色|一块西瓜|Beige background.|Dark green|a watermelon slice
TIDE|navy|white|a pale seashell|Navy background.|White|a seashell
RUST|cream|brown|a brown anchor|Cream background.|Brown|a brown anchor
FROST|dark blue|white|a snowflake|Dark blue background.|White|a snowflake
RED FIN|white|red|a red fish|White background.|Red|a red fish
CANDLE|black|gold|a burning candle|Black background.|Gold|a lit candle
SLOW RIDE|pink|blue|a blue bicycle|Pink background.|Blue|a blue bicycle
BEANS|beige|black|a black coffee cup|Beige background.|Black|a black cup
CORAL|white|orange|a single orange starfish|White background.|Orange|an orange starfish
BLOOM|pale green|magenta|a pink tulip|Pale green background.|Magenta|a pink tulip
PANDA|yellow|black|a panda face|Yellow background.|Black|a panda face
RADIO|dark gray|yellow|a vintage yellow radio|Dark gray background.|Yellow|a yellow radio
LIME|mint green|dark green|a sliced lime|Mint green background.|Dark green|a sliced lime
""".strip().splitlines()
    for i, line in enumerate(layouts):
        word, bg, fg, obj, background, colour, what = line.split("|")
        zh = i < 12
        up = bool(i % 2)
        sign = "above" if up else "below"
        where = "上方" if up else "下方"
        tb = [-208, -214, -97, 214] if up else [101, -214, 209, 214]
        ob = [-62, -133, 211, 133] if up else [-207, -133, 70, 133]
        if zh:
            desc = f"简明的{bg}海报。{obj}的{where}是标题「{word}」。图片里只有这个标题和图案。"
        else:
            desc = f'Graphic poster with a {bg} background. The title "{word}" is centered {sign} {obj}. No other writing.'
        prompt = poster(
            word,
            desc,
            obj,
            tb,
            ob,
            fg + ("标题，单行" if zh else " capitals, one line"),
        )
        add(
            "layout",
            "zh" if zh else "en",
            prompt,
            f"Exact main title.|{colour} lettering {sign} the main graphic.|The main graphic shows {what}.|{background}",
            word,
        )
    counts = Counter((k["lang"], k["category"]) for k in out)
    if (
        len(counts) != 12
        or set(counts.values()) != {12}
        or len({r["prompt"] for r in out}) != 144
    ):
        raise ValueError(counts)
    return out
