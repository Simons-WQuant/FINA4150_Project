"""Constrained SSVI with monotone ATM total variance, calibrated to cleaned SPX quotes."""
import csv
import json
from pathlib import Path

import numpy as np

from vol_surface import _arbitrage_checks, _pchip_value_derivative, _pchip_slopes

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "Input/spx_model_input_2026-12-10_v2.csv"


class Surface:
    def forward(self, t):
        return self.spot * np.exp((self.rate - self.dividend) * np.asarray(t))

    def components(self, t, y):
        theta, slope = _pchip_value_derivative(self.times, self.theta, np.asarray(t))
        phi = self.eta / np.sqrt(theta + self.offset)
        x = phi * np.asarray(y)
        root = np.hypot(x + self.rho, np.sqrt(1 - self.rho**2))
        shape = (1 + self.rho*x + root)/2
        dx = (self.rho + (x+self.rho)/root)/2
        return theta, slope, phi, x, root, shape, dx

    def total_variance(self, t, y):
        theta, _, _, _, _, shape, _ = self.components(t, y)
        return theta * shape

    def implied_vol(self, t, y):
        theta, slope, _, _, _, shape, _ = self.components(t, y)
        ratio = np.divide(theta, t, out=np.array(slope), where=np.asarray(t)>0)
        return np.sqrt(ratio * shape)

    def local_variance(self, t, y):
        theta, slope, phi, x, root, shape, dx = self.components(t, y)
        wt = slope*(shape - dx*x*theta/(2*(theta+self.offset)))
        wy = theta*phi*dx
        wyy = theta*phi**2*(1-self.rho**2)/(2*root**3)
        density = (1-x*dx/(2*shape))**2 - theta*(phi*dx)**2/(4*shape) - wy**2/16 + wyy/2
        return wt/density

    def sigma_loc(self, t, spot):
        if np.any(np.asarray(spot)<=0):
            raise ValueError("Spot must be positive")
        v = self.local_variance(t, np.log(spot/self.forward(t)))
        if np.any(~np.isfinite(v) | (v<=0)):
            raise ValueError("Invalid local variance")
        return np.sqrt(v)


def build_surface(path=INPUT):
    with Path(path).open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    def column(key):
        return np.array([float(row[key]) for row in rows])
    s = Surface()
    for attr, key in [('spot','S0'), ('rate','r'), ('dividend','q')]:
        values = column(key)
        if np.ptp(values)>1e-9:
            raise ValueError("Requires one valuation snapshot")
        setattr(s, attr, values[0])
    t, iv = column("T"), column("IV")
    y = np.log(column("K")/s.forward(t))
    s.times = np.r_[0., np.unique(t)]
    s.max_maturity = s.times[-1]
    atm = []
    for tenor in s.times[1:]:
        idx = np.flatnonzero(t==tenor)
        idx = idx[np.argsort(y[idx])]
        atm.append(tenor*np.interp(0., y[idx], iv[idx])**2)
    s.theta = np.r_[0., atm]
    if np.any(np.diff(s.theta)<=0) or np.min(_pchip_slopes(s.times,s.theta))<=0:
        raise ValueError("ATM nodes need a strictly increasing term structure")
    theta = np.interp(t,s.times,s.theta)
    def loss(params):
        rho, eta, offset = params
        if not (-.995<rho<.995 and eta>0 and offset>0):
            return np.inf
        phi_max_t = eta/np.sqrt(theta.max()+offset)
        if max(theta.max()*phi_max_t,theta.max()*phi_max_t**2)*(1+abs(rho))>=4:
            return np.inf
        x = y*eta/np.sqrt(theta+offset)
        model = np.sqrt(theta/(2*t)*(1+rho*x+np.hypot(x+rho,np.sqrt(1-rho*rho))))
        return np.mean((model-iv)**2)
    params = np.array([-.7,.9,.0003])
    for scale in 0.5**np.arange(12):
        for _ in range(20):
            previous = params.copy()
            for direction in np.diag([.12,.25,.0005])*scale:
                params = min([params,params+direction,params-direction],key=loss)
            if np.array_equal(params,previous):
                break
    s.rho,s.eta,s.offset = params
    s.rmse = np.sqrt(loss(params))
    return s


if __name__ == "__main__":
    s = build_surface()
    out = ROOT/"ssvi_results"
    out.mkdir(exist_ok=True)
    checks = _arbitrage_checks(s)
    days = np.arange(185)
    levels = np.array([1.,1.05,1.15,1.25])
    daily = s.sigma_loc(days[:,None]/365,s.spot*levels)
    np.savetxt(out/"daily_local_vol.csv",np.column_stack([days,daily]),delimiter=",",
               header="day,S100,S105,S115,S125",comments="")
    report = dict(rho=s.rho,eta=s.eta,offset=s.offset,rmse=s.rmse,checks=checks,
                  theta=s.theta.tolist(),times=s.times.tolist())
    (out/"calibration.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(s.rmse,checks)

