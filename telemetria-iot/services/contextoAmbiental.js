'use strict';

/**
 * Contexto ambiental (DHT11) de una fotografía. Es informativo: nunca interviene en la clase del modelo.
 *
 * Todas las fechas se comparan con el reloj de MariaDB, que también fecha las mediciones; así el desfase de ese
 * reloj respecto a UTC no influye.
 */
const VENTANA_S = 60;
const SIN_MEDICION = 'Sin medición ambiental asociada';
const RANGO_DHT11 = { temperatura: [0, 50], humedad: [20, 90] };

function numero(valor) {
  if (valor === null || valor === undefined || valor === '') return null;
  const n = Number(valor);
  return Number.isFinite(n) ? n : null;
}

/** Avisos de una lectura fuera del rango de medida del DHT11. No corrige ni descarta el valor. */
function avisosDHT11(temperatura, humedad) {
  const t = numero(temperatura);
  const h = numero(humedad);
  const avisos = [];
  if (t !== null && (t < RANGO_DHT11.temperatura[0] || t > RANGO_DHT11.temperatura[1])) {
    avisos.push(`Temperatura fuera del rango del DHT11 (${RANGO_DHT11.temperatura.join('–')} °C)`);
  }
  if (h !== null && (h < RANGO_DHT11.humedad[0] || h > RANGO_DHT11.humedad[1])) {
    avisos.push(`Humedad fuera del rango del DHT11 (${RANGO_DHT11.humedad.join('–')} %)`);
  }
  return avisos;
}

/**
 * Medición más cercana al instante en que llegó la fotografía, dentro de ±VENTANA_S.
 * segundosDesdeRecepcion descuenta lo que tardó la inferencia.
 */
async function buscarMedicionCercana(conexion, segundosDesdeRecepcion) {
  const edad = Math.max(0, Math.round(Number(segundosDesdeRecepcion) || 0));
  const [[reloj]] = await conexion.query(
    `SELECT DATE_FORMAT(NOW() - INTERVAL ? SECOND, '%Y-%m-%d %H:%i:%s') AS recepcion`, [edad]);
  const [filas] = await conexion.query(`
    SELECT id_medicion, temperatura, humedad,
           TIMESTAMPDIFF(SECOND, ?, fecha_hora) AS diferencia_s
    FROM mediciones
    WHERE fecha_hora BETWEEN ? - INTERVAL ${VENTANA_S} SECOND AND ? + INTERVAL ${VENTANA_S} SECOND
      AND temperatura IS NOT NULL AND humedad IS NOT NULL
    ORDER BY ABS(TIMESTAMPDIFF(SECOND, ?, fecha_hora)), id_medicion DESC
    LIMIT 1
  `, Array(4).fill(reloj.recepcion));
  return { recepcion: reloj.recepcion, medicion: filas[0] || null };
}

/** Descripción pública del contexto. Sin medición válida no devuelve ningún valor. */
function describirAmbiente({ idMedicion, temperatura, humedad, diferenciaS } = {}) {
  const t = numero(temperatura);
  const h = numero(humedad);
  const d = numero(diferenciaS);
  if (idMedicion == null || t === null || h === null || d === null || Math.abs(d) > VENTANA_S) {
    return { estado: 'sin_medicion', mensaje: SIN_MEDICION, temperatura: null, humedad: null, diferencia_s: null, avisos: [] };
  }
  return { estado: 'asociada', mensaje: null, temperatura: t, humedad: h, diferencia_s: d, avisos: avisosDHT11(t, h) };
}

module.exports = { VENTANA_S, SIN_MEDICION, avisosDHT11, buscarMedicionCercana, describirAmbiente };
