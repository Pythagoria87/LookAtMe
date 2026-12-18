"""convert: unit conversion (length, mass, volume, area, time, speed, data, energy, pressure, temperature). Table-driven."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NAME = 'convert'
DESC = 'unit conversion, e.g. 5 mi to km, 70 F to C, 2 cups to ml'
ARGS = {'value': 'number', 'from_unit': 'unit to convert from', 'to_unit': 'unit to convert to'}
CONFIRM = False
DIRECT = True
ROUTE_ORDER = 10
_N = r'(-?\d+(?:[.,]\d+)?)'
_U = r'([a-zA-Z°µ][a-zA-Z°µ/ .²³0-9]*?)'
ROUTES = [
    (r'^(?:please\s+)?(?:convert\s+)?(?:what(?:\'s| is)\s+)?' + _N + r'\s*' + _U + r'\s+(?:to|in|into|as)\s+' + _U + r'[\s?.!]*$',
     lambda m: _route(m.group(1), m.group(2), m.group(3))),
    (r'^how many\s+' + _U + r'\s+(?:are\s+)?(?:in|is|are)\s+' + _N + r'\s*' + _U + r'[\s?.!]*$',
     lambda m: _route(m.group(2), m.group(3), m.group(1))),
]
# factor to the base unit of each dimension
D = {
 'length': ({'m': 1, 'km': 1e3, 'cm': .01, 'mm': .001, 'um': 1e-6, 'nm': 1e-9, 'mi': 1609.344, 'yd': .9144, 'ft': .3048,
             'in': .0254, 'nmi': 1852}, {'meter': 'm', 'metre': 'm', 'kilometer': 'km', 'kilometre': 'km', 'centimeter': 'cm',
             'millimeter': 'mm', 'micrometer': 'um', 'micron': 'um', 'nanometer': 'nm', 'mile': 'mi', 'yard': 'yd', 'foot': 'ft',
             'feet': 'ft', 'inch': 'in', 'inches': 'in', 'nautical mile': 'nmi', 'µm': 'um'}),
 'mass': ({'kg': 1, 'g': .001, 'mg': 1e-6, 'ug': 1e-9, 't': 1000, 'lb': .45359237, 'oz': .028349523125, 'st': 6.35029318},
          {'kilogram': 'kg', 'kilo': 'kg', 'gram': 'g', 'milligram': 'mg', 'microgram': 'ug', 'mcg': 'ug', 'µg': 'ug', 'tonne': 't',
           'ton': 't', 'metric ton': 't', 'pound': 'lb', 'lbs': 'lb', 'ounce': 'oz', 'stone': 'st'}),
 'volume': ({'l': 1, 'ml': .001, 'cl': .01, 'dl': .1, 'm3': 1000, 'gal': 3.785411784, 'qt': .946352946, 'pt': .473176473,
             'cup': .2365882365, 'floz': .0295735295625, 'tbsp': .01478676478125, 'tsp': .00492892159375, 'cm3': .001},
            {'liter': 'l', 'litre': 'l', 'milliliter': 'ml', 'millilitre': 'ml', 'gallon': 'gal', 'quart': 'qt', 'pint': 'pt',
             'fl oz': 'floz', 'fluid ounce': 'floz', 'tablespoon': 'tbsp', 'teaspoon': 'tsp', 'cc': 'cm3', 'm³': 'm3', 'cubic meter': 'm3'}),
 'area': ({'m2': 1, 'km2': 1e6, 'cm2': 1e-4, 'ha': 1e4, 'acre': 4046.8564224, 'ft2': .09290304, 'mi2': 2589988.110336, 'in2': .00064516},
          {'square meter': 'm2', 'sq m': 'm2', 'm²': 'm2', 'hectare': 'ha', 'acres': 'acre', 'square feet': 'ft2', 'sq ft': 'ft2',
           'square foot': 'ft2', 'square mile': 'mi2', 'sq mi': 'mi2', 'km²': 'km2', 'square kilometer': 'km2', 'square inch': 'in2'}),
 'time': ({'s': 1, 'ms': .001, 'min': 60, 'h': 3600, 'day': 86400, 'week': 604800, 'year': 31557600},
          {'sec': 's', 'second': 's', 'millisecond': 'ms', 'minute': 'min', 'hour': 'h', 'hr': 'h', 'days': 'day', 'd': 'day',
           'weeks': 'week', 'wk': 'week', 'years': 'year', 'yr': 'year'}),
 'speed': ({'m/s': 1, 'km/h': 1/3.6, 'mph': .44704, 'kn': .514444, 'ft/s': .3048},
           {'kph': 'km/h', 'kmh': 'km/h', 'kmph': 'km/h', 'knot': 'kn', 'kt': 'kn', 'mi/h': 'mph', 'fps': 'ft/s'}),
 'data': ({'b': 1, 'kb': 1e3, 'mb': 1e6, 'gb': 1e9, 'tb': 1e12, 'kib': 1024, 'mib': 1024**2, 'gib': 1024**3, 'tib': 1024**4, 'bit': .125},
          {'byte': 'b', 'kilobyte': 'kb', 'megabyte': 'mb', 'gigabyte': 'gb', 'terabyte': 'tb', 'bits': 'bit'}),
 'energy': ({'j': 1, 'kj': 1e3, 'cal': 4.184, 'kcal': 4184, 'wh': 3600, 'kwh': 3.6e6},
            {'joule': 'j', 'kilojoule': 'kj', 'calorie': 'cal', 'kilocalorie': 'kcal', 'watt hour': 'wh', 'kilowatt hour': 'kwh'}),
 'pressure': ({'pa': 1, 'kpa': 1e3, 'bar': 1e5, 'psi': 6894.757293168, 'atm': 101325, 'mmhg': 133.322387415},
              {'pascal': 'pa', 'kilopascal': 'kpa', 'atmosphere': 'atm'}),
}
TEMP = {'c': 'c', 'celsius': 'c', '°c': 'c', 'f': 'f', 'fahrenheit': 'f', '°f': 'f', 'k': 'k', 'kelvin': 'k'}

def norm(u):
    u = re.sub(r'\s+', ' ', (u or '').strip().lower().rstrip('.')).replace('degrees ', '').replace('degree ', '')
    if u in TEMP:
        return 'temp', TEMP[u]
    for cands in (u, u[:-1] if u.endswith('s') else None, u[:-2] if u.endswith('es') else None):
        if not cands:
            continue
        for dim, (f, al) in D.items():
            if cands in f:
                return dim, cands
            if cands in al:
                return dim, al[cands]
    return None, None

def convert(v, a, b):
    da, ua = norm(a); db, ub = norm(b)
    if not da or not db:
        raise ValueError(f'unknown unit {a if not da else b!r}')
    if da != db:
        raise ValueError(f'cannot convert {da} to {db}')
    if da == 'temp':
        c = {'c': v, 'f': (v - 32) * 5 / 9, 'k': v - 273.15}[ua]
        return {'c': c, 'f': c * 9 / 5 + 32, 'k': c + 273.15}[ub]
    f = D[da][0]
    return v * f[ua] / f[ub]

def _route(v, a, b):
    da, _ = norm(a); db, _ = norm(b)
    return {'value': v, 'from_unit': a, 'to_unit': b} if da and db else None

def run(value, from_unit, to_unit):
    try:
        v = float(str(value).replace(',', '.'))
        r = convert(v, from_unit, to_unit)
    except ValueError as e:
        return f'Error: {e}'
    return f'{v:g} {from_unit.strip()} = {r:.6g} {to_unit.strip()}'
