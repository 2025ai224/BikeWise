import base64
import math

from src.scene import ANIMATION, draw_lane, get_sky


def to_image(svg):
    """Streamlit removes raw SVG, so every picture is sent as an image."""

    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# ---------- Round instruments ----------

# The needle turns from -120 degrees (lowest value) to 120 degrees (highest value)
TURN = 120


def get_angle(value, low, high):
    """Change a value into the angle of the needle."""

    part = (value - low) / (high - low)
    return -TURN + min(max(part, 0), 1) * 2 * TURN


def dial(label, value, low, high, text, unit="", steps=5, start=None, big=False):
    """
    One round instrument with a needle.
    start is the old value: the needle moves from there to the new value.
    """

    numbers = ""

    for i in range(steps + 1):
        number = low + (high - low) * i / steps
        angle = math.radians(get_angle(number, low, high))
        x = 50 + 33 * math.sin(angle)
        y = 50 - 33 * math.cos(angle)
        numbers += f'<i style="left:{x:.1f}%;top:{y:.1f}%">{number:g}</i>'

    old_angle = get_angle(low if start is None else start, low, high)
    new_angle = get_angle(value, low, high)

    # A new name for every movement, so the browser starts the animation again
    name = f"turn{int(old_angle * 10)}x{int(new_angle * 10)}".replace("-", "m")

    return f'''
    <div class="dial{' big' if big else ''}">
      <style>@keyframes {name} {{ from {{ transform: rotate({old_angle:.1f}deg); }} }}</style>
      <div class="ticks"></div>{numbers}
      <div class="needle" style="transform:rotate({new_angle:.1f}deg);animation-name:{name}"></div>
      <div class="hub"></div>
      <b>{text}<small>{unit}</small></b><span>{label}</span>
    </div>'''


def display(label, text, note):
    """One round instrument with a digital text and no needle."""

    return (
        f'<div class="dial digital"><em>{label}</em><b>{text}</b>'
        f"<span>{note}</span></div>"
    )


# ---------- The handlebar that holds the instruments ----------

def draw_handlebar():

    grips = ""

    for x, side in [(0, 1), (1000, -1)]:
        ribs = "".join(
            f'<path d="M{x + 16 + i * 14} 92V148" stroke="#0A0D12" stroke-width="5"/>' for i in range(13)
        )
        lever = x + 100 + 100 * side
        grips += (
            f'<path d="M{lever + 40 * side} 128Q{lever - 40 * side} 178 {lever - 190 * side} 190" '
            'fill="none" stroke="#1B2430" stroke-width="13" stroke-linecap="round"/>'
            f'<path d="M{lever + 40 * side} 125Q{lever - 40 * side} 174 {lever - 188 * side} 186" '
            'fill="none" stroke="#8D9AAA" stroke-width="3" stroke-linecap="round"/>'
            f'<rect x="{x}" y="88" width="200" height="64" rx="26" fill="url(#rubber)"/>{ribs}'
            f'<rect x="{x}" y="96" width="200" height="9" rx="4" fill="#FFFFFF" opacity="0.2"/>'
            f'<rect x="{lever - 14}" y="82" width="28" height="76" rx="7" fill="url(#coral)"/>'
        )

    return f'''
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 210" preserveAspectRatio="none">
      <defs>
        <linearGradient id="chrome" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#8794A3"/><stop offset="0.16" stop-color="#FFFFFF"/>
          <stop offset="0.38" stop-color="#C2CCD6"/><stop offset="0.62" stop-color="#76828F"/>
          <stop offset="0.8" stop-color="#E6ECF1"/><stop offset="1" stop-color="#5C6874"/>
        </linearGradient>
        <linearGradient id="rubber" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#56606E"/><stop offset="0.35" stop-color="#262D37"/>
          <stop offset="1" stop-color="#0E1217"/>
        </linearGradient>
        <linearGradient id="coral" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#FFB08A"/><stop offset="0.4" stop-color="#F0603A"/>
          <stop offset="1" stop-color="#A3310F"/>
        </linearGradient>
      </defs>
      <rect x="190" y="98" width="820" height="44" fill="url(#chrome)"/>
      {grips}
    </svg>'''


def make_cockpit(instruments):
    """A handlebar with the given instruments on it."""

    return (
        f'<div class="cockpit"><img src="{to_image(draw_handlebar())}" alt="">'
        f'<div class="dials">{"".join(instruments)}</div></div>'
    )


# ---------- The page around the instruments ----------

def set_sky(hour, weather):
    """The sky behind the whole page has the color of the chosen hour."""

    top, bottom, text_style = get_sky(hour, weather)
    light = 0.45 if text_style == "light" else 1

    return (
        f"<style>.stApp {{ --sky-top: {top}; --sky-bottom: {bottom}; "
        f"--light: {light}; }}</style>"
    )


def make_road():
    """A short road with riders, for the welcome page."""

    svg = f'''
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 210" preserveAspectRatio="xMidYMax slice">
      <style>{ANIMATION}</style>
      <defs><linearGradient id="beam"></linearGradient></defs>
      <rect y="140" width="1600" height="70" fill="#56697C"/>
      <rect y="136" width="1600" height="8" fill="#DCE5EC"/>
      <path d="M0 178H1600" stroke="#FFFFFF" stroke-width="4" stroke-dasharray="44 32" opacity="0.85"/>
      {draw_lane(4, 156, 1.5, "lane-near", 90, 0, False)}
    </svg>'''

    return f'<img class="road" src="{to_image(svg)}" alt="People riding bikes">'


def draw_wheel():
    """The bicycle wheel of the welcome page."""

    spokes = "".join(
        f'<path d="M{200 + 16 * math.cos(math.radians(a * 20 + 70)):.1f} {200 + 16 * math.sin(math.radians(a * 20 + 70)):.1f}'
        f'L{200 + 158 * math.cos(math.radians(a * 20)):.1f} {200 + 158 * math.sin(math.radians(a * 20)):.1f}'
        f'M{200 + 16 * math.cos(math.radians(a * 20 - 60)):.1f} {200 + 16 * math.sin(math.radians(a * 20 - 60)):.1f}'
        f'L{200 + 158 * math.cos(math.radians(a * 20 + 10)):.1f} {200 + 158 * math.sin(math.radians(a * 20 + 10)):.1f}"/>'
        for a in range(18)
    )
    tread = "".join(
        f'<path d="M200 8V17" transform="rotate({a * 6} 200 200)"/>' for a in range(60)
    )

    return f'''
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">
      <circle cx="200" cy="200" r="180" fill="none" stroke="#1C232D" stroke-width="25"/>
      <g stroke="#4B5665" stroke-width="5">{tread}</g>
      <circle cx="200" cy="200" r="163" fill="none" stroke="#F2F6F9" stroke-width="12"/>
      <circle cx="200" cy="200" r="157" fill="none" stroke="#93A1B0" stroke-width="3"/>
      <g stroke="#8C9AA9" stroke-width="1.8" fill="none">{spokes}</g>
      <rect x="180" y="62" width="40" height="17" rx="5" fill="#FF8A1F" stroke="#B4520A"/>
      <rect x="180" y="321" width="40" height="17" rx="5" fill="#FF8A1F" stroke="#B4520A"/>
    </svg>'''


def make_wheel():

    return (
        f'<div class="wheel"><img src="{to_image(draw_wheel())}" alt="">'
        '<div class="hub-cap">BW</div></div>'
    )
