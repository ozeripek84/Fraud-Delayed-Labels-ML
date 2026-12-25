// Runs web/model.json in the browser. No libraries, no network, nothing that is typed is sent anywhere.
// Not financial advice: the model learned from synthetic applications.
//
// predict(model, x, perDay) returns, as src/fraud_delayed_labels/webmodel.py does,
//   probability: of fraud
//   top_share:   the share of a month's applications that are at least as risky
//   review:      whether a team that reviews perDay applications a day would look at this one
// x holds every name in model.limits (a number, or null if unknown) and in model.choices (one of the words).

function walk(nodes, row) {
  let n = nodes[0];
  while (n.length > 1) {
    const v = row[n[0]];
    n = nodes[v === null ? n[4] : v <= n[1] ? n[2] : n[3]];
  }
  return n[0];
}

export function predict(model, x, perDay = 200) {
  const row = model.columns.map((c) => {
    const [name, word] = c.split("=");
    return word ? Number(x[name] === word) : x[name];
  });
  const total = model.trees.reduce((sum, nodes) => sum + walk(nodes, row), 0);
  const probability = 1 / (1 + Math.exp(-total));
  const below = model.ranks.filter((r) => r <= probability).length;
  const top_share = 1 - below / (model.ranks.length + 1);
  return { probability, top_share, review: top_share <= (perDay * 30) / model.applications_a_month };
}

// Names of the numbers that lie outside anything the model has seen.
export function outside(model, x) {
  return Object.keys(model.limits).filter(
    (k) => x[k] !== null && (x[k] < model.limits[k][0] || x[k] > model.limits[k][2]),
  );
}
