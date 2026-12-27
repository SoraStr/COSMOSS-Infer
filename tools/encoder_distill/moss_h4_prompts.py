"""Development images, four prompts per category, two per language. Exclude all from final evaluation."""

import json

from moss_downstream import CASES


def poster(title, description, foreground, box, shape_box, caption):
    return json.dumps(
        dict(
            summary=dict(meta=["poster"], canvas="single", caption=description),
            items=[
                dict(label="text", text=title, caption=caption, bbox=box),
                dict(label="object", caption=foreground, bbox=shape_box),
            ],
            bbox_coord_space="abs_centralized",
            bbox_format="yxyx",
        ),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def development():
    items = []

    def add(category, lang, text, checks, label="", name=None):
        statements = checks.split("|")
        assert len(statements) == 4
        items.append(
            dict(
                id=name or f"d{len(items):02d}",
                category=category,
                lang=lang,
                prompt=text,
                checks=statements,
                text=label,
            )
        )

    add(
        "scene",
        "zh",
        "雨后的青石板巷子里，一辆蓝色自行车靠在砖墙边。水洼倒映出暖黄色的路灯，夜景摄影。",
        "A bicycle is present.|The bicycle is blue.|An alley with paving and a brick wall is visible.|Warm lights are reflected on wet ground at night.",
    )
    add(
        "scene",
        "zh",
        "水墨画，远山被雾气遮住，一座小石桥跨过溪流，桥边有几竿青竹。",
        "Ink wash style.|A small stone bridge crosses water.|Bamboo near the bridge.|Misty distant mountains.",
    )
    add(
        "scene",
        "en",
        "An old red fishing boat tied to a wooden pier, calm water reflecting a pale orange sunset, realistic photograph.",
        "Red fishing boat.|Wooden pier beside the boat.|Orange sunset reflected in water.|Photographic style.",
    )
    add(
        "scene",
        "en",
        "A watercolor of a snowy cottage under a violet evening sky, yellow glowing windows, dark pine trees.",
        "A cottage surrounded by snow.|Violet sky.|Yellow glowing windows and pine trees.|Watercolor style.",
    )
    add(
        "object",
        "zh",
        "一只橘色狐狸蜷在一把旧木椅上，脖子上围着绿色围巾。白色背景，儿童绘本插画。",
        "An orange fox.|Fox is curled on a wooden chair.|Fox wears a green scarf.|Storybook illustration on a white ground.",
    )
    add(
        "object",
        "zh",
        "白底商品摄影，一支紫色钢笔斜放在摊开的米色笔记本上，笔尖为金色。",
        "Purple fountain pen.|Gold-colored nib.|Open cream notebook.|Pen lies diagonally on the notebook.",
    )
    add(
        "object",
        "en",
        "Studio photo of a brass padlock with a key inserted in it, both resting on rough dark fabric, close-up.",
        "A brass padlock.|A key.|The key is inserted in the lock.|Dark textured fabric under the lock.",
    )
    add(
        "object",
        "en",
        "A bright yellow toucan with a long orange beak perched on a branch with red berries, vintage travel illustration.",
        "A toucan.|Yellow plumage and a long orange bill.|Perched on a branch.|Red berries visible.",
    )
    add(
        "count",
        "zh",
        "俯拍白色桌面，恰好三把蓝色雨伞，全部合拢，并排放置。",
        "Umbrellas visible.|Exactly three umbrellas.|All umbrellas blue and closed.|Side by side on white surface.",
    )
    add(
        "count",
        "zh",
        "桌上摆着四只白色瓷碗，每只碗中只有一个红色草莓。俯视摄影。",
        "Four white bowls.|Strawberries are visible.|Exactly one strawberry per bowl.|Overhead photographic view.",
    )
    add(
        "count",
        "en",
        "A studio photograph of exactly five separate orange traffic cones in a straight line on gray pavement.",
        "Traffic cones.|Exactly five cones.|Cones are orange.|Arranged in a straight row on gray ground.",
    )
    add(
        "count",
        "en",
        "An overhead view of two green apples and three purple plums on a white ceramic plate. No other fruit.",
        "Two apples.|Three plums.|Green apples and purple plums.|White plate, seen from above.",
    )
    add(
        "space",
        "zh",
        "浅灰背景，左边一把小提琴，右边一只红色闹钟，二者之间有一只白色马克杯。",
        "Violin.|Red alarm clock.|White mug.|Violin left, mug center, clock right.",
    )
    add(
        "space",
        "zh",
        "一只绿色鹦鹉站在木箱的正上方，一只黄色小鸭站在木箱的左侧。白色背景。",
        "A green parrot.|A wooden crate.|A yellow duck.|Parrot above the crate and duck to its left.",
    )
    add(
        "space",
        "en",
        "A black kettle to the left of a tall white vase, with a red rose standing in the vase, neutral backdrop.",
        "Black kettle.|Tall white vase.|Kettle is left of vase.|A red rose in the vase.",
    )
    add(
        "space",
        "en",
        "Top-down flat lay on beige linen. A blue envelope below a gold compass, a small key to the right of the envelope.",
        "Blue envelope.|Gold compass.|Envelope below compass.|Key to the right of the envelope.",
    )
    add(
        "text",
        "zh",
        "正面拍摄一家茶馆，大红色的横向招牌上清楚地写着四个金色大字「云山茶社」。画面无其他字。",
        "The large sign reads exactly 云山茶社.|Single horizontal line.|Golden letters on a red sign.|Front view of a tea shop.",
        "云山茶社",
    )
    add(
        "text",
        "zh",
        "白底明信片，中央只有两个黑色毛笔字「春野」，右下角一枚红色印章。",
        "The main inscription reads exactly 春野.|Large black calligraphy.|A red seal in the lower right.|White card with the inscription centered.",
        "春野",
    )
    add(
        "text",
        "en",
        'A dark green rectangular street sign with the exact words "OAK ROAD" in white capitals, centered on one line.',
        "The inscription reads exactly OAK ROAD.|White uppercase letters.|One centered line.|Dark green rectangular street sign.",
        "OAK ROAD",
    )
    add(
        "text",
        "en",
        'A round yellow sticker bearing just the word "PEACH" in bold red letters, on a white background.',
        "The inscription reads exactly PEACH.|Bold red letters.|Round yellow sticker.|White background.",
        "PEACH",
    )
    for j, (lang, title, caption, obj, style, checks) in enumerate(
        [
            (
                "zh",
                "秋声",
                "白底海报，上方黑色标题「秋声」，下方一片红色枫叶。",
                "一片红色枫叶",
                "横排，黑色大字",
                "Main title reads exactly 秋声.|Black title above leaf.|One red maple leaf.|White background.",
            ),
            (
                "zh",
                "深海",
                "浅蓝底海报，下方深蓝色标题「深海」，上方一只白鲸。",
                "一只白色鲸鱼",
                "深蓝色横排大字",
                "Title reads exactly 深海.|Dark blue title below the whale.|A white whale.|Light blue background.",
            ),
            (
                "en",
                "CITRUS",
                "Cream poster. Green heading CITRUS above a sliced orange.",
                "One orange cut in half",
                "Bold green uppercase letters",
                "Heading reads exactly CITRUS.|Green heading above orange.|A sliced orange.|Cream background.",
            ),
            (
                "en",
                "ORBIT",
                "Black poster with a large white title ORBIT beneath a silver ringed planet.",
                "Silver planet with rings",
                "Single line, white uppercase letters",
                "Title reads exactly ORBIT.|White title below planet.|Silver planet with visible rings.|Black background.",
            ),
        ]
    ):
        box = [-218, -204, -105, 204] if j % 2 == 0 else [108, -204, 218, 204]
        ob = [-64, -139, 208, 139] if j % 2 == 0 else [-218, -139, 64, 139]
        add("layout", lang, poster(title, caption, obj, box, ob, style), checks, title)
    return items


def prompts(split):
    if split == "dev":
        return development()
    if split == "legacy":
        return [
            dict(
                id=k,
                category="legacy",
                prompt=v,
                lang="en" if k in ("binding", "english") else "zh",
                checks=[],
                text="",
            )
            for k, v in CASES.items()
        ]
    if split == "test":
        from moss_h4_benchmark import heldout

        return heldout()
    raise ValueError(split)
