"""GeoPackage output with a QGIS style stored inside (layer_styles), so QGIS opens the
file already coloured. Pure sqlite3 + shapely: the GPU server has no vector GDAL bindings."""

import json
import math
import sqlite3
from pathlib import Path

import shapely
from shapely.geometry import shape


_WGS84_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
              'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')


def categorized_qml(attr: str, categories: list[tuple[str, str, str]], kind: str) -> str:
    """QGIS style: one colour per value of `attr`. categories = (value, label, "#rrggbb");
    kind is "line" or "fill"."""
    cats, symbols = [], []
    for i, (value, label, colour) in enumerate(categories):
        rgb = ",".join(str(int(colour[k:k + 2], 16)) for k in (1, 3, 5)) + ",255"
        cats.append(f'<category symbol="{i}" value="{value}" label="{label}" render="true"/>')
        if kind == "line":
            props = {"line_color": rgb, "line_width": "0.8", "line_width_unit": "MM",
                     "capstyle": "round", "joinstyle": "round", "line_style": "solid"}
            layer_class = "SimpleLine"
        else:
            props = {"color": rgb.rsplit(",", 1)[0] + ",90", "outline_color": rgb, "outline_width": "0.5",
                     "outline_width_unit": "MM", "style": "solid", "outline_style": "solid",
                     "joinstyle": "bevel"}
            layer_class = "SimpleFill"
        options = "".join(f'<Option name="{k}" value="{v}" type="QString"/>' for k, v in props.items())
        legacy = "".join(f'<prop k="{k}" v="{v}"/>' for k, v in props.items())
        symbols.append(f'<symbol type="{kind}" name="{i}" alpha="1" clip_to_extent="1" force_rhr="0">'
                       f'<layer class="{layer_class}" pass="0" locked="0" enabled="1">'
                       f'<Option type="Map">{options}</Option>{legacy}</layer></symbol>')
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>"
            '<qgis version="3.28.0" styleCategories="Symbology">'
            f'<renderer-v2 type="categorizedSymbol" attr="{attr}" symbollevels="0" forceraster="0" enableorderby="0">'
            f'<categories>{"".join(cats)}</categories><symbols>{"".join(symbols)}</symbols>'
            '</renderer-v2></qgis>')


def write(path: Path, collection: dict, layer: str, qml: str, description: str = "") -> None:
    """A WGS84 FeatureCollection as a GeoPackage with a QGIS style stored inside, so QGIS shows
    the features in their colours as soon as the file is opened.
    Written with sqlite3 only (GeoPackage 1.3), as the server has no vector GDAL bindings."""
    features = collection["features"]
    rank = ("INTEGER", "REAL", "TEXT")  # a column takes the widest type any value needs
    columns: dict[str, str] = {}
    for feature in features:
        for key, value in feature["properties"].items():
            if value is None:
                columns.setdefault(key, "INTEGER")
                continue
            kind = ("INTEGER" if isinstance(value, (bool, int)) else
                    "REAL" if isinstance(value, float) else "TEXT")
            columns[key] = max(columns.get(key, kind), kind, key=rank.index)
    geoms = [shape(f["geometry"]) for f in features]
    types = {g.geom_type.upper() for g in geoms}
    geom_type = types.pop() if len(types) == 1 else "GEOMETRY"
    bounds = shapely.total_bounds(geoms) if geoms else [None] * 4

    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    try:
        db.executescript(f"""
            PRAGMA application_id = 1196444487; PRAGMA user_version = 10300;
            CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);
            CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL,
                m TINYINT NOT NULL, PRIMARY KEY (table_name, column_name));
            CREATE TABLE layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT,
                f_table_schema TEXT, f_table_name TEXT, f_geometry_column TEXT, styleName TEXT,
                styleQML TEXT, styleSLD TEXT, useAsDefault BOOLEAN, description TEXT, owner TEXT,
                ui TEXT, update_time DATETIME DEFAULT CURRENT_TIMESTAMP);
        """)
        db.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
            ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", None),
            ("Undefined geographic SRS", 0, "NONE", 0, "undefined", None),
            ("WGS 84 geodetic", 4326, "EPSG", 4326, _WGS84_WKT, None)])
        names = list(columns)
        cols = "".join(f', "{n}" {columns[n]}' for n in names)
        db.execute(f'CREATE TABLE "{layer}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {geom_type}{cols})')
        db.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id)"
                   " VALUES (?, 'features', ?, ?, ?, ?, ?, 4326)", (layer, layer, *map(_num, bounds)))
        db.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', ?, 4326, 0, 0)", (layer, geom_type))
        header = b"GP\x00\x01" + (4326).to_bytes(4, "little")  # version 0, little endian, no envelope
        rows = []
        for feature, geom in zip(features, geoms):
            blob = header + shapely.to_wkb(geom, byte_order=1, output_dimension=2)
            props = feature["properties"]
            rows.append([blob, *(_cell(props.get(n)) for n in names)])
        marks = ",".join("?" * (len(names) + 1))
        quoted = "".join(f', "{n}"' for n in names)
        db.executemany(f'INSERT INTO "{layer}" (geom{quoted}) VALUES ({marks})', rows)
        db.execute("INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column,"
                   " styleName, styleQML, styleSLD, useAsDefault, description, owner, ui)"
                   " VALUES ('', '', ?, 'geom', ?, ?, '', 1, ?, '', '')",
                   (layer, layer, qml, description))
        db.commit()
    finally:
        db.close()


def _num(value):
    return None if value is None or not math.isfinite(value) else float(value)


def _cell(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return value
