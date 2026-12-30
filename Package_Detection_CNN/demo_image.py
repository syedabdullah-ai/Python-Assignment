"""Original procedural inspection illustration. Contains no dataset images or personal data."""
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import random

def build_demo_image():
    """Render one visibly crushed, torn cardboard box for the sample workflow."""
    rng = random.Random(19)
    w, h = 960, 600
    img = Image.new("RGB", (w, h))
    pixels = img.load()
    for y in range(h):
        for x in range(w):
            shade = int(12 * (1 - abs(x - w * .5) / w) + 18 * y / h + rng.randrange(-4, 5))
            pixels[x, y] = (122 + shade, 132 + shade, 137 + shade)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w, 155), fill=(97, 111, 116))
    draw.line((0, 155, w, 155), fill=(72, 89, 97), width=3)
    shadows = Image.new("RGBA", (w, h))
    ImageDraw.Draw(shadows).ellipse((130, 355, 851, 545), fill=(21, 26, 29, 135))
    img = Image.alpha_composite(img.convert("RGBA"), shadows.filter(ImageFilter.GaussianBlur(20))).convert("RGB")
    def face(poly, color, count=800):
        ImageDraw.Draw(img).polygon(poly, fill=color)
        xs, ys = zip(*poly)
        grain = Image.new("RGBA", (w, h))
        gd = ImageDraw.Draw(grain)
        for _ in range(count):
            x, y = rng.randrange(min(xs), max(xs)+1), rng.randrange(min(ys), max(ys)+1)
            gd.point((x, y), fill=(62, 40, 26, rng.randrange(15, 45)))
        mask = Image.new("L", (w, h))
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        img.paste(Image.alpha_composite(img.convert("RGBA"), grain).convert("RGB"), (0,0), mask)
        ImageDraw.Draw(img).line(poly+[poly[0]], fill=(86, 54, 25), width=3, joint="curve")
    # The deformed top and crushed front edge are deliberate illustration details.
    top=[(187,247),(332,166),(755,210),(616,285),(563,255),(514,281)]
    front=[(187,247),(514,281),(563,255),(616,285),(602,487),(187,435)]
    side=[(616,285),(755,210),(755,420),(602,487)]
    face(front,(172,119,69),2200)
    face(side,(139,91,49),1700)
    face(top,(207,160,99),1800)
    draw = ImageDraw.Draw(img)
    draw.polygon([(332,198),(385,177),(658,228),(603,257)],fill=(219,188,135))
    draw.line((336,198,600,257),fill=(238,211,163),width=3)
    # Folded / torn area, with corrugation and dark recess.
    tear=[(465,278),(491,321),(470,354),(511,340),(526,385),(559,354),(579,376),
          (590,322),(616,285),(563,255),(514,281)]
    draw.polygon(tear,fill=(60,41,28))
    face([(465,278),(491,321),(470,354),(503,334),(514,281)],(194,142,86),700)
    face([(511,340),(526,385),(559,354),(563,255),(529,308)],(203,153,95),900)
    face([(579,376),(590,322),(616,285),(600,341)],(132,82,46),450)
    for i in range(7):
        draw.line((470+i*7,278+i,490+i*5,310+i),fill=(129,89,47),width=2)
    draw.line((201,265,459,302),fill=(153,98,57),width=3)
    draw.line((602,487,579,420,591,389),fill=(96,60,34),width=3)
    draw.line((584,449,520,459,493,443),fill=(102,65,37),width=4)
    draw.line((579,436,503,446),fill=(206,155,97),width=2)
    draw.polygon([(242,317),(350,330),(350,399),(242,383)], fill=(221,215,191))
    draw.text((255,338),"SAMPLE",fill=(53,58,55),font=ImageFont.load_default())
    for x in range(254,335,5):
        draw.line((x,361,x,378),fill=(73,77,69),width=rng.randint(1,3))
    return img
