// =========================================================================
// inspect_2023_prototype.js — GEE Code Editor Interactive Visual QC
// BD-SoilMoisture (Phase 1 Prototype, v2 Q1 Peer-Review Hardened)
// Paste into https://code.earthengine.google.com/ to inspect Feb & Aug 2023
// over Sunamganj Haor, Barind Tract, Jamuna Chars, and Khulna Coast.
// =========================================================================

var bd = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
  .filter(ee.Filter.eq('country_na', 'Bangladesh'))
  .geometry().dissolve(100);

var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').clip(bd);
var jrcOcc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).clip(bd);
var intertidal = ee.ImageCollection('UQ/murray/Intertidal/v1_1/global_intertidal').max().unmask(0).clip(bd);
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation').clip(bd);
var slope = ee.Terrain.slope(dem);

var staticExcl = jrcOcc.gte(80).or(wc.eq(80)).or(wc.eq(95)).or(wc.eq(50)).or(intertidal.gt(0));
var cropland = wc.eq(40);

function linToDb(img) {
  return img.max(1e-6).log10().multiply(10.0);
}

function prepS1(im) {
  var ang = im.select('angle');
  var vv = im.select('VV');
  var vh = im.select('VH');
  var valid = ang.gt(30.0).and(ang.lt(45.5)).and(vv.gt(1e-3)).and(vh.gt(3.16e-4));
  var cosInc = ang.multiply(Math.PI / 180.0).cos();
  var hillFactor = ee.Image(1.0).where(slope.gt(5.0), ee.Image(1.0).divide(cosInc));
  var vvCorr = vv.multiply(hillFactor).updateMask(valid).rename('VV_lin');
  var vhCorr = vh.multiply(hillFactor).updateMask(valid).rename('VH_lin');
  return ee.Image.cat([vvCorr, vhCorr, linToDb(vvCorr).rename('VV_dB'), linToDb(vhCorr).rename('VH_dB'), ang.updateMask(valid)]);
}

function inspectWindow(label, d0, d1, showByDefault) {
  var s1All = ee.ImageCollection('COPERNICUS/S1_GRD_FLOAT')
    .filterBounds(bd)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));

  var t0 = ee.Date(d0);
  var pre = s1All.filterDate(t0.advance(-60, 'day'), t0.advance(-12, 'day')).map(prepS1);
  var vvPreMin = pre.select('VV_dB').min().unmask(-12.0);
  var vhPreMin = pre.select('VH_dB').min().unmask(-18.0);

  var cur = s1All.filterDate(d0, d1).map(prepS1).select(['VV_lin', 'VH_lin', 'angle']).mean();
  var vvDb = linToDb(cur.select('VV_lin')).clip(bd);
  var vhDb = linToDb(cur.select('VH_lin')).clip(bd);

  var openWater = vhDb.lt(-21.5).or(vvDb.lt(-16.0)).and(staticExcl.not());
  var paddyDB = cropland.and(staticExcl.not()).and(openWater.not())
    .and(vvPreMin.lt(-15.5).or(vhPreMin.lt(-21.0)))
    .and(vvDb.subtract(vvPreMin).gt(4.5))
    .and(vvDb.gt(-10.5))
    .and(vvDb.subtract(vhDb).gt(8.5));

  var smap = ee.ImageCollection('NASA/SMAP/SPL3SMP_E/006')
    .filterDate(d0, d1).select('soil_moisture_am').mean().clip(bd);

  Map.addLayer(vvDb, {min: -20, max: -5}, label + ' | S1 VV (dB)', false);
  Map.addLayer(openWater.selfMask(), {palette: ['0066ff']}, label + ' | Open Water (30m)', showByDefault);
  Map.addLayer(paddyDB.selfMask(), {palette: ['ff00aa']}, label + ' | Emergent Flooded Paddy DB (30m)', showByDefault);
  Map.addLayer(smap, {min: 0.05, max: 0.55, palette: ['f7fcb9','addd8e','41ab5d','238443','084594']}, label + ' | SMAP /006 AM', false);
}

Map.centerObject(bd, 7);
inspectWindow('Feb 2023 (Dry/Boro)', '2023-02-05', '2023-02-17', false);
inspectWindow('Aug 2023 (Monsoon)',  '2023-08-05', '2023-08-17', true);

// Quick zoom bookmarks (uncomment to jump directly):
// Map.setCenter(91.25, 24.90, 10); // Sunamganj Haor
// Map.setCenter(88.65, 24.75, 10); // Barind Tract (Rajshahi/Naogaon)
// Map.setCenter(89.75, 24.60, 10); // Jamuna Floodplain / Chars
// Map.setCenter(89.50, 22.50, 10); // Khulna Coastal Polders & Sundarbans
