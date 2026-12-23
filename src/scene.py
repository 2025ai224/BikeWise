import base64
import math


# One bike in the picture stands for this many rentals
RENTALS_PER_BIKE = 40

# Movement of the bikes, wheels and rain
ANIMATION = """
.lane-near { animation: ride 26s linear infinite; }
.lane-far { animation: ride 38s linear infinite; }
.wheel { animation: spin 1.6s linear infinite; }
.drop { animation: fall 0.9s linear infinite; }
.leg { animation: pedal 1.6s linear infinite; }
.other-leg { animation-delay: -0.8s; }
.clouds { animation: drift 60s ease-in-out infinite alternate; }

@keyframes ride { from { transform: translateX(-1600px); } to { transform: translateX(0); } }
/* Eight positions of the leg in one turn of the pedals */
@keyframes pedal {
  0%, 100% { d: path("M13 -32L29.2 -19.4L27.5 2.0h5"); }
  12.5% { d: path("M13 -32L24.2 -14.9L25.6 6.6h5"); }
  25% { d: path("M13 -32L20.7 -13.0L21.0 8.5h5"); }
  37.5% { d: path("M13 -32L22.7 -14.0L16.4 6.6h5"); }
  50% { d: path("M13 -32L26.0 -16.2L14.5 2.0h5"); }
  62.5% { d: path("M13 -32L29.4 -19.7L16.4 -2.6h5"); }
  75% { d: path("M13 -32L31.5 -23.2L21.0 -4.5h5"); }
  87.5% { d: path("M13 -32L31.5 -23.3L25.6 -2.6h5"); }
}
@keyframes drift { from { transform: translateX(-60px); } to { transform: translateX(60px); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes fall { from { transform: translateY(-40px); } to { transform: translateY(40px); } }

/* Stop movement for people who turned animations off */
@media (prefers-reduced-motion: reduce) {
  .lane-near, .lane-far, .wheel, .drop, .leg, .clouds { animation: none; }
}
"""

# Leg position used when animations are off
FIRST_LEG = "M13 -32L24.2 -14.9L25.6 6.6h5"

# Riders: shirt, trousers, skin, hair
RIDERS = [
    ("#FFC533", "#2B4468", "#B9785A", "#2A1B14"),
    ("#FFFFFF", "#7A4B35", "#F0C3A0", "#8A4B22"),
    ("#2E8C80", "#1E2B3F", "#7B4A32", "#17110E"),
    ("#8FC1E8", "#3B3B52", "#D99B75", "#3B2417"),
    ("#F07F5A", "#41586F", "#F3CDB0", "#D9A441"),
    ("#6C5AA8", "#22324A", "#9A6242", "#1D1411"),
]


def get_sky(hour, weather):
    """Return the top color, bottom color and text style of the sky."""

    if hour < 5 or hour >= 21:
        return "#0E1F47", "#34508A", "light"      # night
    if weather >= 2 and hour < 19:
        return "#8FA8BA", "#DDE7ED", "dark"       # grey sky
    if hour < 8:
        return "#5E7FC0", "#FFC9A3", "dark"       # sunrise
    if hour < 17:
        return "#6DBDEB", "#D6EFFA", "dark"       # day
    if hour < 19:
        return "#6AA8DE", "#FFD8C2", "dark"       # late afternoon
    return "#3B3B7E", "#F08A6B", "light"          # sunset


def draw_bike(x, y, size, number, is_dark):
    """Return the SVG of one bike with a rider. The number picks the rider."""

    shirt, trousers, skin, hair = RIDERS[number % len(RIDERS)]
    long_hair = number % 2 == 1

    wheel = (
        '<g class="wheel"><circle r="15" fill="none" stroke="#1B2733" '
        'stroke-width="3.2"/><circle r="12.8" fill="none" stroke="#C5CED6" '
        'stroke-width="1"/><path d="M-13 0H13M0 -13V13M-9 -9L9 9M-9 9L9 -9" '
        'stroke="#C5CED6" stroke-width="0.7"/></g>'
    )

    leg = f'd="{FIRST_LEG}" fill="none" stroke-linejoin="round" stroke-linecap="round"'

    light = ""

    if is_dark:
        light = '<path d="M58 -30L190 -6V14Z" fill="url(#beam)"/>'

    head = f'<path d="M22 -73A8.5 8.5 0 0 1 38.5 -72Q31 -76 22 -66Z" fill="{hair}"/>'

    if long_hair:
        head += f'<path d="M23 -74Q11 -70 13 -56Q20 -58 25 -65Z" fill="{hair}"/>'
    else:
        head += '<path d="M20.5 -72A9.5 9.5 0 0 1 39.5 -73Z" fill="#E9EEF2"/>'

    return f'''
    <g transform="translate({x} {y}) scale({size})">
      <ellipse cx="23" cy="17" rx="46" ry="4" fill="#0B1626" opacity="0.28"/>
      {light}
      <path class="leg other-leg" {leg} stroke="{trousers}" stroke-width="6.5" opacity="0.75"/>
      {wheel}
      <g transform="translate(46 0)">{wheel}</g>
      <path d="M-17 -5A18 18 0 0 1 12 -14M29 -6A18 18 0 0 1 58 -13"
            fill="none" stroke="#A81F2D" stroke-width="3" stroke-linecap="round"/>
      <path d="M0 0L21 2L14 -24ZM21 2L39 -20M46 0L38 -32"
            fill="none" stroke="#D7303F" stroke-width="4.2"
            stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M8 -27H19M38 -32L36 -38H42" fill="none" stroke="#1B2733"
            stroke-width="4" stroke-linecap="round"/>
      <path d="M44 -36H60L57 -23H46Z" fill="#33424F"/>
      <circle cx="21" cy="2" r="4" fill="#1B2733"/>
      <path class="leg" {leg} stroke="{trousers}" stroke-width="7.5"/>
      <path d="M8 -32Q9 -50 20 -59Q29 -61 30 -54L20 -30Q13 -27 8 -32Z" fill="{shirt}"/>
      <path d="M25 -55L31 -43L40 -39" fill="none" stroke="{shirt}"
            stroke-width="5.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="41" cy="-39" r="2.8" fill="{skin}"/>
      <path d="M25 -58L28 -66" stroke="{skin}" stroke-width="5"/>
      <circle cx="30.5" cy="-69" r="7.6" fill="{skin}"/>
      {head}
    </g>'''


def draw_lane(bikes, y, size, css_class, start, first_rider, is_dark):
    """Place bikes evenly in one lane. The lane is repeated so it can loop."""

    if bikes == 0:
        return ""

    svg = ""
    space = 1600 / bikes

    for copy in [-1600, 0, 1600]:
        for i in range(bikes):
            shift = (i * 37) % 23                 # small uneven gaps
            x = round(copy + start + i * space + shift)
            svg += draw_bike(x, y, size, first_rider + i, is_dark)

    return f'<g class="{css_class}">{svg}</g>'


def get_tree_color(month, is_dark):
    """Trees change with the season, like the cherry trees in Washington DC."""

    if month in [3, 4]:                           # cherry blossom
        return "#A8708F" if is_dark else "#F5A9C0"
    if month in [5, 6, 7, 8]:                     # summer green
        return "#2F6650" if is_dark else "#4E9B63"
    if month in [9, 10, 11]:                      # autumn orange
        return "#A0643A" if is_dark else "#E08A3C"
    return "#8FA3BC" if is_dark else "#DCE8F0"    # winter frost


def draw_city(is_dark):
    """Draw the buildings, the Washington Monument and the Capitol."""

    back_color = "#2A4272" if is_dark else "#9DBBD3"
    front_color = "#1D3157" if is_dark else "#5D83A5"
    stone_color = "#C9D3E8" if is_dark else "#F7FAFC"
    window_color = "#FFD978" if is_dark else "#A9C4D8"

    city = ""

    # Far buildings
    for i in range(27):
        height = 70 + (i * 41) % 60
        city += f'<rect x="{i * 60}" y="{430 - height}" width="61" height="{height}" fill="{back_color}"/>'

    # Haze makes the far buildings look far away
    city += '<rect y="270" width="1600" height="160" fill="url(#haze)"/>'

    # Washington Monument, with one side in shade
    city += f'<path d="M1010 430L1018 205L1027 188L1036 205L1044 430Z" fill="{stone_color}"/>'
    city += '<path d="M1027 188L1036 205L1044 430H1030Z" fill="#12304A" opacity="0.13"/>'

    # Capitol: base, columns, dome and top
    city += (
        f'<g fill="{stone_color}">'
        '<rect x="1240" y="382" width="250" height="48"/>'
        '<rect x="1310" y="352" width="110" height="32"/>'
        '<rect x="1327" y="322" width="76" height="32"/>'
        '<path d="M1325 324C1325 262 1405 262 1405 324Z"/>'
        '<rect x="1358" y="258" width="14" height="22"/>'
        '<path d="M1363 258L1365 240L1367 258Z"/></g>'
        '<path d="M1372 278C1410 284 1405 324 1405 324V430H1490V382H1420V352H1403V322H1382C1388 300 1382 284 1372 278Z" '
        'fill="#12304A" opacity="0.1"/>'
    )

    for i in range(16):
        city += f'<rect x="{1250 + i * 15}" y="392" width="5" height="38" fill="{front_color}" opacity="0.45"/>'

    for i in range(5):
        city += f'<rect x="{1334 + i * 14}" y="330" width="5" height="20" fill="{front_color}" opacity="0.45"/>'

    # Near buildings, only where they do not hide the landmarks
    for i in range(20):
        height = 44 + (i * 29) % 52
        x = i * 50
        city += f'<rect x="{x}" y="{430 - height}" width="51" height="{height}" fill="{front_color}"/>'

        for row in range(height // 18):
            for column in range(3):
                if (i + row * 2 + column) % 3 != 0:
                    city += (
                        f'<rect x="{x + 9 + column * 13}" y="{438 - height + row * 18}" '
                        f'width="6" height="8" fill="{window_color}"/>'
                    )

    return city


def draw_trees_and_lamps(month, is_dark):
    """Draw the trees and street lamps along the road."""

    color = get_tree_color(month, is_dark)
    svg = ""

    for i in range(11):
        x = 40 + i * 150
        size = 0.95 + (i * 7) % 4 * 0.12          # not all trees are equal

        svg += (
            f'<g transform="translate({x} 432) scale({size})">'
            '<ellipse cx="6" cy="1" rx="34" ry="4" fill="#0B1626" opacity="0.2"/>'
            '<path d="M-4 0L-2 -40H2L4 0ZM0 -28L-14 -48M0 -32L13 -50" '
            'fill="#6B5344" stroke="#6B5344" stroke-width="3"/>'
            f'<g fill="{color}"><circle cx="0" cy="-74" r="24"/>'
            '<circle cx="-22" cy="-58" r="19"/><circle cx="22" cy="-58" r="19"/>'
            '<circle cx="0" cy="-52" r="20"/></g>'
            '<g fill="#FFFFFF" opacity="0.16"><circle cx="-7" cy="-81" r="13"/>'
            '<circle cx="-26" cy="-64" r="9"/><circle cx="16" cy="-66" r="9"/></g>'
            '<path d="M-38 -50Q0 -24 41 -52Q36 -36 20 -39Q0 -26 -18 -39Q-34 -38 -38 -50Z" '
            'fill="#12304A" opacity="0.16"/></g>'
        )

        lamp = x + 75
        svg += f'<path d="M{lamp} 432V362H{lamp + 16}" fill="none" stroke="#12304A" stroke-width="4"/>'

        if is_dark:
            svg += f'<path d="M{lamp + 10} 366H{lamp + 24}L{lamp + 58} 452H{lamp - 24}Z" fill="url(#lamp)"/>'
            svg += f'<circle cx="{lamp + 17}" cy="365" r="6" fill="#FFF1C2"/>'

    return svg


def make_scene(hour, weather, bikes, month, when_text, compare_text):
    """Build the full street picture as HTML."""

    top, bottom, text_style = get_sky(hour, weather)
    is_dark = text_style == "light"

    # Sun from 6 am to 7 pm, moon for the rest. Both move along a curve.
    if 6 <= hour < 20:
        progress = (hour - 6) / 13
        body_color = "#FFE08A"
    else:
        progress = ((hour - 20) % 24) / 9
        body_color = "#F2F4FF"

    body_x = round(780 + progress * 700)
    body_y = round(330 - 180 * math.sin(math.pi * progress))

    sun = (
        f'<circle cx="{body_x}" cy="{body_y}" r="190" fill="url(#glow)"/>'
        f'<circle cx="{body_x}" cy="{body_y}" r="38" fill="{body_color}"/>'
    )

    # Craters on the moon
    if body_color == "#F2F4FF":
        for dx, dy, size in [(-12, -8, 8), (12, 6, 6), (-4, 16, 5), (10, -16, 4)]:
            sun += f'<circle cx="{body_x + dx}" cy="{body_y + dy}" r="{size}" fill="#CFD6EA"/>'

    if weather == 3:
        sun = ""                                  # hidden behind the clouds

    # Stars at night
    stars = ""

    if is_dark and weather == 1:
        for i in range(60):
            x = 700 + (i * 367) % 900             # right side, away from the text
            y = 20 + (i * i * 31) % 270
            stars += f'<circle cx="{x}" cy="{y}" r="{1.2 + i % 3 * 0.5}" fill="#FFFFFF" opacity="0.85"/>'

    # Clouds and rain
    clouds = ""
    rain = ""

    if weather >= 2:
        for x, y in [(880, 95), (1080, 165), (1270, 80), (1450, 150)]:
            clouds += (
                f'<g transform="translate({x} {y})" fill="url(#cloud)">'
                '<circle cx="0" cy="0" r="38"/><circle cx="46" cy="-20" r="48"/>'
                '<circle cx="98" cy="0" r="38"/>'
                '<rect x="-36" y="0" width="170" height="38" rx="19"/></g>'
            )

    if weather == 3:
        for i in range(110):
            x = (i * 173) % 1600
            y = 40 + (i * 89) % 440
            rain += f'<path d="M{x} {y}l-6 24" stroke="#FFFFFF" stroke-width="2" opacity="0.65"/>'

    # Share the bikes between two lanes
    count = math.ceil(bikes / RENTALS_PER_BIKE)
    near = math.ceil(count / 2)
    far = count - near

    road = "#2C3A54" if is_dark else "#68798A"
    path = "#3C4C68" if is_dark else "#C9D1D6"

    # A wet road reflects light
    wet = ""

    if weather == 3:
        for i in range(24):
            wet += (
                f'<ellipse cx="{(i * 211) % 1600}" cy="{455 + (i * 53) % 118}" '
                'rx="70" ry="3" fill="#FFFFFF" opacity="0.18"/>'
            )
    far_start = 480 + 800 / max(near, 1)

    svg = f'''
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 580" width="1600" height="580">
      <style>{ANIMATION}</style>
      <defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="{top}"/>
        <stop offset="0.75" stop-color="{bottom}"/>
      </linearGradient>
      <linearGradient id="haze" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="{bottom}" stop-opacity="0.15"/>
        <stop offset="1" stop-color="{bottom}" stop-opacity="0.75"/>
      </linearGradient>
      <linearGradient id="road" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="{road}" stop-opacity="0.85"/>
        <stop offset="1" stop-color="{road}"/>
      </linearGradient>
      <linearGradient id="cloud" x1="0" y1="-60" x2="0" y2="40" gradientUnits="userSpaceOnUse">
        <stop offset="0" stop-color="{"#5B6B8A" if is_dark else "#F1F5F8"}"/>
        <stop offset="1" stop-color="{"#3B4967" if is_dark else "#A9B9C6"}"/>
      </linearGradient>
      <linearGradient id="lamp" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#FFE9A8" stop-opacity="0.6"/>
        <stop offset="1" stop-color="#FFE9A8" stop-opacity="0"/>
      </linearGradient>
      <linearGradient id="beam">
        <stop offset="0" stop-color="#FFF3C9" stop-opacity="0.75"/>
        <stop offset="1" stop-color="#FFF3C9" stop-opacity="0"/>
      </linearGradient>
      <radialGradient id="glow">
        <stop offset="0" stop-color="{body_color}" stop-opacity="0.65"/>
        <stop offset="1" stop-color="{body_color}" stop-opacity="0"/>
      </radialGradient></defs>
      <rect width="1600" height="580" fill="url(#sky)"/>
      {stars}
      {sun}
      <g class="clouds">{clouds}</g>
      {draw_city(is_dark)}
      <rect y="428" width="1600" height="152" fill="#1B2733"/>
      <rect y="428" width="1600" height="152" fill="url(#road)"/>
      <rect y="424" width="1600" height="14" fill="{path}"/>
      <rect y="438" width="1600" height="3" fill="#12304A" opacity="0.35"/>
      {wet}
      {draw_trees_and_lamps(month, is_dark)}
      <path d="M0 503H1600" stroke="#FFFFFF" stroke-width="4" stroke-dasharray="44 32" opacity="0.8"/>
      {draw_lane(far, 473, 0.92, "lane-far", far_start, 3, is_dark)}
      {draw_lane(near, 550, 1.25, "lane-near", 480, 0, is_dark)}
      <g class="drop">{rain}</g>
    </svg>'''

    # Streamlit removes raw SVG, so the picture is sent as an image
    image = base64.b64encode(svg.encode()).decode()

    return f'''
    <div class="street">
      <img src="data:image/svg+xml;base64,{image}" alt="Street with {count} bikes">
      <div class="sky-text {text_style}">
        <div class="brand">BikeWise</div>
        <div class="when">{when_text}</div>
        <div class="count">{bikes:,}<span>bikes rented</span></div>
        <div class="compare">{compare_text}</div>
      </div>
    </div>'''