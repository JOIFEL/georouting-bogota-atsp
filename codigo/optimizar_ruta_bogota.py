import pandas as pd
import osmnx as ox
import networkx as nx
import pyomo.environ as pyo
import folium

# Datos de entrada
data = [
    ("N0", "origen", "Bodega - Corferias", 4.629126193393268, -74.08997679927344),
    ("N1", "entrega", "Universidad Compensar", 4.621037464212334, -74.07302808392886),
    ("N2", "entrega", "Éxito Chapinero", 4.640078158861526, -74.06600085558274),
    ("N3", "entrega", "Movistar Arena", 4.649277585517109, -74.07736407145538),
    ("N4", "entrega", "Salitre Mágico", 4.669493710109449, -74.09074277667932),
    ("N5", "entrega", "Tintal Plaza", 4.694230968464202, -74.08677402064711),
    ("N6", "entrega", "Primavera Plaza", 4.7044489353332, -74.10361919358434),
    ("N7", "entrega", "Hayuelos", 4.6641403491264715, -74.13167216660248),
]
puntos = pd.DataFrame(data, columns=["id", "tipo", "nombre", "lat", "lon"])

# Descarga y modelado de red vial
ox.settings.use_cache = True
G = ox.graph_from_place("Bogotá, Colombia", network_type="drive")

# Proyección a nodos y matriz de costos
puntos["nodo_cercano"] = ox.distance.nearest_nodes(G, X=puntos["lon"].values, Y=puntos["lat"].values)
ids = puntos["id"].tolist()
mapa_id_nodo = dict(zip(puntos["id"], puntos["nodo_cercano"]))
matriz_costos = pd.DataFrame(index=ids, columns=ids, dtype=float)

for i in ids:
    nodo_i = mapa_id_nodo[i]
    distancias = nx.single_source_dijkstra_path_length(G, nodo_i, weight="length")
    for j in ids:
        nodo_j = mapa_id_nodo[j]
        matriz_costos.loc[i, j] = distancias.get(nodo_j, float("inf"))

# Modelo ATSP con MTZ
N = puntos["id"].tolist()
origen_id = puntos[puntos["tipo"] == "origen"]["id"].iloc[0]
C = {(i, j): float(matriz_costos.loc[i, j]) for i in N for j in N}

model = pyo.ConcreteModel()
model.N = pyo.Set(initialize=N)
model.x = pyo.Var(model.N, model.N, domain=pyo.Binary)
model.u = pyo.Var(model.N, domain=pyo.NonNegativeIntegers, bounds=(0, len(N)-1))

def objective_rule(model):
    return sum(C[i, j] * model.x[i, j] for i in model.N for j in model.N if i != j)
model.obj = pyo.Objective(rule=objective_rule, sense=pyo.minimize)

def salida_rule(model, i):
    return sum(model.x[i, j] for j in model.N if j != i) == 1
def entrada_rule(model, j):
    return sum(model.x[i, j] for i in model.N if i != j) == 1
def no_loops_rule(model, i):
    return model.x[i, i] == 0
def mtz_rule(model, i, j):
    if i != j and i != origen_id and j != origen_id:
        return model.u[i] - model.u[j] + len(N) * model.x[i, j] <= len(N) - 1
    return pyo.Constraint.Skip

model.salida = pyo.Constraint(model.N, rule=salida_rule)
model.entrada = pyo.Constraint(model.N, rule=entrada_rule)
model.no_loops = pyo.Constraint(model.N, rule=no_loops_rule)
model.subtour = pyo.Constraint(model.N, model.N, rule=mtz_rule)

solver = pyo.SolverFactory("glpk")
result = solver.solve(model, tee=False)

# Extracción de solución
arcos_seleccionados = []
for i in model.N:
    for j in model.N:
        if i != j and pyo.value(model.x[i, j]) > 0.5:
            arcos_seleccionados.append((i, j, C[(i, j)]))

siguiente = {i: j for i, j, _ in arcos_seleccionados}
ruta = [origen_id]
visitados = {origen_id}
actual = origen_id
while True:
    actual = siguiente.get(actual)
    if actual is None:
        break
    ruta.append(actual)
    if actual == origen_id:
        break
    if actual in visitados:
        break
    visitados.add(actual)

# Mapa interactivo
rutas_tramos = []
ruta_nodos_grafo = [mapa_id_nodo[nodo_id] for nodo_id in ruta]
for i in range(len(ruta_nodos_grafo) - 1):
    origen_tramo = ruta_nodos_grafo[i]
    destino_tramo = ruta_nodos_grafo[i + 1]
    tramo = nx.shortest_path(G, origen_tramo, destino_tramo, weight="length")
    rutas_tramos.append(tramo)

centro = [puntos["lat"].mean(), puntos["lon"].mean()]
mapa = folium.Map(location=centro, zoom_start=12)

for _, row in puntos.iterrows():
    icono = folium.Icon(color="red", icon="home", prefix="fa") if row["tipo"] == "origen" else folium.Icon(color="blue", icon="info-sign")
    folium.Marker(
        location=[row["lat"], row["lon"]],
        popup=f"{row['id']} - {row['nombre']}",
        icon=icono
    ).add_to(mapa)

for tramo in rutas_tramos:
    coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in tramo]
    folium.PolyLine(locations=coords, color="green", weight=5, opacity=0.8).add_to(mapa)

mapa.save("route_map.html")
print("Distancia óptima (km):", pyo.value(model.obj)/1000)
print("Ruta:", " -> ".join(ruta))