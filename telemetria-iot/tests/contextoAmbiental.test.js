'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { avisosDHT11, describirAmbiente, SIN_MEDICION } = require('../services/contextoAmbiental');
const { guardarDiagnostico, normalizarHistorial } = require('../services/diagnosticosRepository');
const { servicioConfigurado, validarRespuestaIA } = require('../services/inferenceClient');

const RECEPCION = '2026-12-13 10:00:00';
const ia = {
  estadoDecision: 'aceptada', resultadoBD: 'Sana', clasePropuesta: 'Sano', confianza: 91,
  modelo: 'MobileNetV3Large_E3_P2', motivosRevision: [], probabilidadesPct: { Sano: 91 },
};

function pool(medicion) {
  const ops = [];
  const conexion = {
    beginTransaction: async () => {}, commit: async () => {}, rollback: async () => {}, release: () => {},
    query: async (sql, valores) => {
      ops.push({ sql, valores });
      if (sql.includes('AS recepcion')) return [[{ recepcion: RECEPCION }]];
      if (sql.includes('FROM mediciones')) return [medicion ? [medicion] : []];
      throw new Error('Consulta inesperada');
    },
    execute: async (sql, valores) => { ops.push({ sql, valores }); return [{ insertId: 7, affectedRows: 1 }]; },
  };
  return { ops, promise: () => ({ getConnection: async () => conexion }) };
}
const guardar = (db, extra = {}) => guardarDiagnostico(db, {
  bytes: Buffer.from([255, 216, 255]), mime: 'image/jpeg', resultadoIA: ia,
  calcularRiesgo: () => 'Bajo', asociarMedicion: true, ...extra,
});

test('sin medición a ±60 s no se usa la última disponible', async () => {
  const db = pool(null);
  const r = await guardar(db);
  assert.equal(r.id_medicion, null);
  assert.equal(r.temperatura, null);
  assert.equal(r.riesgo, null);
  assert.equal(r.ambiente.mensaje, 'Sin medición ambiental asociada');
  const consulta = db.ops.find(o => o.sql.includes('FROM mediciones'));
  assert.match(consulta.sql, /BETWEEN \? - INTERVAL 60 SECOND AND \? \+ INTERVAL 60 SECOND/);
  assert.deepEqual(consulta.valores, Array(4).fill(RECEPCION));
});

test('la ventana se cuenta desde la llegada de la foto, no desde el fin de la inferencia', async () => {
  const db = pool({ id_medicion: 5, temperatura: 24, humedad: 60, diferencia_s: -12 });
  const r = await guardar(db, { recibidaEn: Date.now() - 75000 });
  assert.deepEqual(db.ops.find(o => o.sql.includes('AS recepcion')).valores, [75]);
  assert.deepEqual(db.ops.find(o => o.sql.includes('UPDATE imagenes')).valores, ['/imagenes/db/7', RECEPCION, 7]);
  assert.equal(r.id_medicion, 5);
  assert.equal(r.ambiente.diferencia_s, -12);
  assert.equal(r.riesgo, 'Bajo');
});

test('una lectura fuera del rango del DHT11 se conserva con aviso y no estima riesgo', async () => {
  const r = await guardar(pool({ id_medicion: 5, temperatura: 24, humedad: 95, diferencia_s: 3 }));
  assert.equal(r.humedad, 95);
  assert.equal(r.riesgo, null);
  assert.equal(r.ambiente.avisos.length, 1);
});

test('el ambiente nunca cambia la clase ni las probabilidades guardadas', async () => {
  const analisis = [];
  for (const m of [null, { id_medicion: 1, temperatura: 49, humedad: 89, diferencia_s: 0 }, { id_medicion: 2, temperatura: 3, humedad: 21, diferencia_s: 0 }]) {
    const db = pool(m);
    await guardar(db);
    const v = db.ops.find(o => o.sql.includes('INSERT INTO analisis_imagen')).valores;
    analisis.push([v[2], v[3], v[6], v[8]]);
  }
  assert.deepEqual(analisis[0], ['Sana', 91, 'Sano', '{"Sano":91}']);
  assert.deepEqual(analisis[1], analisis[0]);
  assert.deepEqual(analisis[2], analisis[0]);
});

test('rango del DHT11: límites incluidos', () => {
  assert.deepEqual(avisosDHT11(0, 20), []);
  assert.deepEqual(avisosDHT11(50, 90), []);
  assert.equal(avisosDHT11(-1, 91).length, 2);
  assert.equal(avisosDHT11(0.3, 0).length, 1);
  assert.deepEqual(avisosDHT11(null, undefined), []);
});

test('historial: una asociación antigua de diez días no se muestra como propia de la foto', () => {
  const fila = { id_medicion: 10573, temperatura: 22, humedad: 95, resultado: 'Sana', riesgo: 'Alto', estado_decision: 'aceptada' };
  const lejana = normalizarHistorial({ ...fila, diferencia_medicion_s: -860400 });
  assert.equal(lejana.temperatura, null);
  assert.equal(lejana.humedad, null);
  assert.equal(lejana.riesgo, null);
  assert.equal(normalizarHistorial({ ...fila, humedad: 65, diferencia_medicion_s: 10 }).riesgo, 'Alto');
  assert.equal(lejana.id_medicion, 10573);            // el registro original sigue identificable
  assert.equal(lejana.ambiente.mensaje, SIN_MEDICION);
  assert.equal(normalizarHistorial({ ...fila, diferencia_medicion_s: -24 }).humedad, 95);
  assert.equal(describirAmbiente().estado, 'sin_medicion');
});

test('el servicio de IA se elige por configuración y vuelve al anterior con una variable', () => {
  const env = { INFERENCE_API_KEY: 'a', INFERENCE_E3P2_API_URL: 'https://e3.example/', INFERENCE_E3P2_API_KEY: 'b' };
  assert.deepEqual(servicioConfigurado(env), { nombre: 'efficientnetb0', endpoint: 'https://servicio-ia-uvas.onrender.com', key: 'a' });
  assert.deepEqual(servicioConfigurado({ ...env, INFERENCE_SERVICE: 'e3_p2' }), { nombre: 'e3_p2', endpoint: 'https://e3.example', key: 'b' });
  assert.throws(() => servicioConfigurado({ INFERENCE_API_KEY: 'a', INFERENCE_SERVICE: 'e3_p2' }), /INFERENCE_E3P2_API_URL/);
  assert.throws(() => servicioConfigurado({ INFERENCE_SERVICE: 'constructor' }), /INFERENCE_SERVICE/);
});

test('E3_P2 con confianza baja conserva la clase y guarda el aviso', () => {
  const r = validarRespuestaIA({
    modelo: 'MobileNetV3Large_E3_P2', clase_propuesta: 'Pudricion leve', estado_decision: 'aceptada',
    confianza_pct: 41.2, motivos_revision: [], avisos: ['confianza_baja'], probabilidades_pct: {},
  });
  assert.equal(r.estadoUva, 'Pudricion leve');
  assert.equal(r.resultadoBD, 'Con deterioro');
  assert.deepEqual(r.motivosRevision, ['confianza_baja']);
});
