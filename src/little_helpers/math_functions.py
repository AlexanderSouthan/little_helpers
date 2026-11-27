# -*- coding: utf-8 -*-

import numpy as np
from scipy import integrate
from scipy.special import erf

from .array_tools import segment_xy_values

def ion_exchange(c_e, q_m, K, c_0):
    """
    Calculate the q_e values of ion exchange with comeptitive Langmuir model
    assuming a 1:1 exchange.

    Parameters
    ----------
    c_e : ndarray
        The equilibrium concentration of the sorbed ion in the supernatant
        after sorption.
    q_m : float
        The ion exchange capacity of the ion exchanger.
    K : float
        The ratio of quilibrium constants of sorbed ion and ion present on the
        ion exchanger before sorption.
    c_0 : float
        The total ion concentration after sorption. This value is equal to the
        initial concentration of the sorbed ion for a 1:1 exchange.

    Returns
    -------
    ndarray
        The equilibrium concentration of the sorbed ion in the ion exchanger.
    """
    c_e = np.asarray(c_e)

    return q_m*K*c_e/(c_0+(K-1)*c_e)

def langmuir_isotherm(c_e, q_m, K_s):
    """
    Calculate the q_e values of a Langmuir isotherm.

    Parameters
    ----------
    c_e : ndarray
        The equilibrium concentrations in the liquid phase. Can have any shape,
        so an (M, N) array may be interpreted as M data rows with N data
        points.
    q_m : float
        The adsorption capacity of the adsorber.
    K_s : float
        The equilibrium constant of adsorption and desorption.

    Returns
    -------
    ndarray
        The equilibrium concentrations q_e in the adsorber. Has the same shape
        like c_e.

    """
    c_e = np.asarray(c_e)

    return q_m * c_e * K_s/(1 + c_e * K_s)

def langmuir_isotherm_hydrogel(c_e, q_m, K_s, phi_h2o, rho_hydrogel=1):
    """
    Calculate the a_e values of a Langmuir isotherm in a hydrogel.

    Parameters
    ----------
    c_e : ndarray
        The equilibrium concentrations in the liquid phase. Can have any shape,
        so an (M, N) array may be interpreted as M data rows with N data
        points. It is assumed that the aqueous phase within the hydrogel has
        the same concentration like c_e.
    q_m : float
        The adsorption capacity of the polymer network within the hydrogel.
    K_s : float
        The equilibrium constant of adsorption and desorption.
    phi_h2o : float
        The volume fraction of water inside the hydrogel.
    rho_hydrogel : float, optional
        The density of the hydrogel in g/mL. The default is 1.

    Returns
    -------
        The equilibrium concentrations a_e in the adsorber. Has the same shape
        like c_e.

    """
    c_e = np.asarray(c_e)

    return c_e*phi_h2o/rho_hydrogel + q_m * c_e * K_s/(1 + c_e * K_s)

def langmuir_comp(c_e_1, c_e_2, q_m, K_s_1, K_s_2):
    """
    Calculate the q_e values of a Langmuir isotherm for competitive adsorption.

    Parameters
    ----------
    c_e_1 : ndarray
        The equilibrium concentrations of adsorbat 1 in the liquid phase. Can 
        have any shape,so an (M, N) array may be interpreted as M data rows
        with N data points.
    c_e_2 : ndarray
        The equilibrium concentrations of adsorbat 2 in the liquid phase. Can 
        have any shape,so an (M, N) array may be interpreted as M data rows
        with N data points.
    q_m : float
        The adsorption capacity of the adsorber.
    K_s_1 : float
        The equilibrium constant of adsorption and desorption of adsorbat 1.
    K_s_2 : float
        The equilibrium constant of adsorption and desorption of adsorbat 2.

    Returns
    -------
    ndarray
        The equilibrium concentrations q_e in the adsorber. Has the same shape
        like c_e.

    """
    c_e_1 = np.asarray(c_e_1)
    c_e_2 = np.asarray(c_e_2)

    return q_m * c_e_1 * K_s_1/(1 + c_e_1 * K_s_1 + c_e_2 * K_s_2)

def langmuir_comp_hydrogel(
        c_e_1, c_e_2, q_m, K_s_1, K_s_2, phi_h2o, rho_hydrogel=1):
    """
    Calculate the q_e values of a Langmuir isotherm for competitive adsorption.

    Contains an extra term that takes the free water in the hydrogel into
    account.

    Parameters
    ----------
    c_e_1 : ndarray
        The equilibrium concentrations of adsorbat 1 in the liquid phase. Can 
        have any shape,so an (M, N) array may be interpreted as M data rows
        with N data points.
    c_e_2 : ndarray
        The equilibrium concentrations of adsorbat 2 in the liquid phase. Can 
        have any shape,so an (M, N) array may be interpreted as M data rows
        with N data points.
    q_m : float
        The adsorption capacity of the adsorber.
    K_s_1 : float
        The equilibrium constant of adsorption and desorption of adsorbat 1.
    K_s_2 : float
        The equilibrium constant of adsorption and desorption of adsorbat 2.
    phi_h2o : float
        The volume fraction of water inside the hydrogel.
    rho_hydrogel : float, optional
        The density of the hydrogel in g/mL. The default is 1.

    Returns
    -------
    ndarray
        The equilibrium concentrations q_e in the adsorber. Has the same shape
        like c_e.

    """
    c_e_1 = np.asarray(c_e_1)
    c_e_2 = np.asarray(c_e_2)

    return (c_e_1*phi_h2o/rho_hydrogel +
            q_m * c_e_1 * K_s_1/(1 + c_e_1 * K_s_1 + c_e_2 * K_s_2))

def conductivity_hydrogel(c_e_1, c_e_2, sigma0, m1, m2, qm1, qm2, ks1_1, ks1_2,
                          ks2_1, ks2_2, phi_h2o, rho_hydrogel):
    c_e_1 = np.asarray(c_e_1)
    c_e_2 = np.asarray(c_e_2)

    sigma = (sigma0 +
             m1 * langmuir_comp_hydrogel(
                 c_e_1, c_e_2, qm1, ks1_1, ks1_2, phi_h2o,
                 rho_hydrogel=rho_hydrogel) + 
             m2 * langmuir_comp_hydrogel(
                 c_e_2, c_e_1, qm2, ks2_1, ks2_2, phi_h2o,
                 rho_hydrogel=rho_hydrogel))

    return sigma

def triangle(x, start_left, start_right, x_max, y_max, y_offset=0):
    """
    Calculate a triangle function. 
    
    The triangle function is zero outside of the triangle and different slopes
    on both sides of the triangle are possible.

    Parameters
    ----------
    x : ndarray
        The x values used for the calculation. Can be any shape, but the
        triangle will always be produced in the last dimension. An (M, N) array
        can therefore be interpreted as M data rows with potentially different
        x values while the triangles are always created at the same x values.
    start_left : float
        The x value where the triangle starts, i.e. the left edge of the
        tiangle.
    start_right : float
        The x value where the triangle stops, i.e. the right edge of the
        triangle.
    x_max : float
        The x value of the triangle maximum/minimum, must be between start_left
        and start_right, otherwise odd results will occur.
    y_max : float
        The y value of the triangle maximum/minimum.
    y_offset : float, optional
        The y value outside of the triangle. Default is 0. If y_offset is
        greater than y_max, the triangle will point downwards, otherwise
        upwards.

    Returns
    -------
    triangle : ndarray
        An array containing the funtion values of the triangle functions. Has
        the same shape like x.

    """
    x = np.asarray(x)

    left_mask = np.logical_and(
        x >= min(start_left, x_max),
        x <= max(start_left, x_max))
    right_mask = np.logical_and(
        x > min(x_max, start_right),
        x <= max(x_max, start_right))

    left_slope = (y_max-y_offset)/(x_max - start_left)
    right_slope = -(y_max-y_offset)/(start_right - x_max)

    triangle = np.full_like(x, y_offset, dtype='float')
    triangle[left_mask] += left_slope * (x[left_mask] - start_left)
    triangle[right_mask] += right_slope * (x[right_mask] - start_right)
    return triangle

def gaussian(x, amp, x_offset, y_offset, sigma):
    """
    Calculate one or a superposition of Gaussian normal distributions.

    Parameters
    ----------
    x : ndarray
        A one-dimensional array with the x values used for calculations.
    amp : float or list of float
        The amplitudes, i.e. the maximum values of the calculated Gauss curve.
        If a single value is given, a single peak is created. If a list of
        values is given, a superposition of several Gauss curves will be
        calculated.
    x_offset : float or list of float
        The x position of the maximum value defined by amp. Must be the same
        shape like amp.
    y_offset : float or list of float
        The y value of the baseline of the Gauss curve. Must be the same shape
        like amp.
    sigma : float or list of float
        The with of the Gauss curve. The full width at half maximum is given by
        2*sqrt(2*ln(2))*sigma. Must be the same shape like amp.

    Returns
    -------
    ndarray
        An array containing the function values of the (superimposed) Gauss
        curves. Has the same shape like x.

    """
    amp = np.array(amp, ndmin=1)
    x_offset = np.array(x_offset, ndmin=1)
    y_offset = np.array(y_offset, ndmin=1)
    sigma = np.array(sigma, ndmin=1)
    return np.sum(
        amp[:, np.newaxis] * np.exp(
            (x - x_offset[:, np.newaxis])**2 /
            (-2 * sigma[:, np.newaxis]**2)) +
        y_offset[:, np.newaxis], axis=0)

def boxcar(x, boxcar_start, boxcar_end, y_offset=0, amp=1):
    """
    Calculate a boxcar function.

    The boxcar function has a constant value inside the box and another value,
    typically zero, outside of the box.

    Parameters
    ----------
    x : ndarray
        A one-dimensional array with the x values used for calculations.
    boxcar_start : float
        The left edge value of the box, must be smaller than boxcar_end.
    boxcar_end : float
        The right edge value of the box, must be greater than boxcar_start.
    y_offset : float, optional
        The value of the boxcar function outside of the box. The default is 0.
    amp : float, optional
        The value of the boxcar function inside the box. The default is 1.

    Returns
    -------
    y_boxcar : ndarray
        An array containing the function values of the boxcar function. Has the
        same shape like x.

    """
    x = np.asarray(x)

    boxcar_mask = np.logical_and(
        x >= min(boxcar_start, boxcar_end),
        x <= max(boxcar_start, boxcar_end))
    y_boxcar = np.full_like(x, y_offset)
    y_boxcar[boxcar_mask] = amp
    return y_boxcar

def boxcar_convolution(x, boxcar_start, boxcar_end, convolution_function,
                       con_func_params, y_offset=0):
    """
    Calculate a convolution of a boxcar function and another function.

    This useful for example to estimate the intensity distribution when a
    Gaussian focus is moved through a layer with constant thickness, e.g. in
    confocal fluorescence or Raman microscopy. In this case,
    concolution_function would be gaussian.

    Parameters
    ----------
    x : ndarray
        A one-dimensional array with the x values used for calculations.
    boxcar_start : float
        The left edge value of the box, must be smaller than boxcar_end.
    boxcar_end : float
        The right edge value of the box, must be greater than boxcar_start.
    convolution_function : callable
        A callable function that takes x as the first parameter and
        con_func_params as additional arguments.
    con_func_params : list of float
        Additional parameters passed to convolution_function.
    y_offset : float, optional
        The value the convoluted function is shifted upwards after calculation.
        The default is 0.

    Returns
    -------
    function_values : ndarray
        An array containing the function values of the convoluted function.
        Has the same shape like x.

    """
    x_spacing = np.abs(x[1]-x[0])
    x_min = x[0]
    x_max = x[-1]
    boxcar_width = abs(boxcar_start - boxcar_end)

    x_addition_datapoints = np.around(
        boxcar_width/(2*x_spacing)).astype(np.uint32)
    x_addition = x_addition_datapoints * x_spacing
    x_min_convolution = x_min - x_addition
    x_max_convolution = x_max + x_addition

    x_values_convolution = np.arange(
        x_min_convolution, x_max_convolution+x_spacing/2, x_spacing)

    y_con_func = convolution_function(x_values_convolution, *con_func_params)
    y_con_func_integral = integrate.cumulative_trapezoid(y_con_func, x_values_convolution,
                                             initial=0)

    function_values = (y_con_func_integral[2*x_addition_datapoints:] -
                       y_con_func_integral[
                           :len(x_values_convolution) -
                           2*x_addition_datapoints] +
                       y_offset)
    return function_values

def piecewise_polynomial(x_values, coefs, segment_borders=[]):
    """
    Calculate the y values of a piecewise polynomial.

    Can also calculate a simple polynomial.

    Parameters
    ----------
    x_values : ndarray
        A 1D array with the length M holding the independent varibale used for
        calculation of the piecewise polynomial.
    coefs : list of ndarray
        A list containing the coefficient vectors of the polynomial equations
        for the data segments. Each list entry must be in a format so that it
        can be passed directly to np.polynomial.polynomial.polyval to calculate
        the polynomial values. If segment borders is left at the default value,
        still a list with only one coefficient vector must be given.
    segment_borders : list of int or float, optional
        The values with respect to x_values at which the data is divided into
        segments. An arbitrary number of segment borders may be given, but it
        is recommended to provide a sorted list in order to avoid confusion.
        If the list is not sorted, it will be sorted. The default is [] meaning
        that only a simple polynomial is calculated.

    Returns
    -------
    ndarray
        The y values of the piecewise polynomial, an array with the same length
        as x_values.

    """

    segment_borders = np.array(segment_borders, ndmin=1)

    if segment_borders.size > 0:
        x_segments = segment_xy_values(x_values, segment_borders)
    else:
        x_segments = [x_values]

    curve_segments = []
    for curr_x, curr_coefs in zip(x_segments, coefs):
        poly_vals = np.polynomial.polynomial.polyval(curr_x, curr_coefs)
        curve_segments.append(poly_vals
                              if len(curve_segments) == len(x_segments)-1
                              else poly_vals[:-1])

    return np.concatenate(curve_segments)

def flory_rehner(v_2s, M_n, v_2r, chi, rho_swelling=1, rho_polymer=1,
                 molar_mass_swelling=18):
    """
    Calculate 1/M_c according to the Flory-Rehner equation.

    Parameters
    ----------
    v_2s : ndarray
        The polymer volume fractions in a hydrogel after swelling to
        equilibrium.
    M_n : float
        Number average molar mass of the polymer before cross-linking.
    v_2r : float
        The polymer volume fraction in the hydrogel after cross-linking but
        before swelling in additional solvent. Often approximated with the
        polymer volume fraction in the solution state before cross-linking.
    chi : float
        The Flory-Huggins interaction parameter for the polymer-solvent pair
        used.
    rho_swelling : float, optional
        The density of the swelling medium in g/mL. Default is 1.
    rho_polymer : float, optional
        The density of the polymer in g/mL. Default is 1.
    molar_mass_swelling : float, optional
        The molar mass of the swelling medium in g/mol. Default is 18.

    Returns
    -------
    ndarray
        The 1/M_c values of the hydrogels, has the same length like v_2s.

    """
    v_2s = np.asarray(v_2s)

    return (
        2/M_n -
        rho_swelling/rho_polymer/molar_mass_swelling*
        (np.log(1-v_2s)+v_2s+chi*v_2s**2)/
        (v_2r*((v_2s/v_2r)**(1/3)-0.5*v_2s/v_2r))
        )

def Herschel_Bulkley(x, yield_stress, k, n):
    x = np.asarray(x)

    return yield_stress + k * x**n

def cum_dist_normal(x_values, sigma, x_offset, amp=1, y_offset=0):
    """
    Cumulative distribution function for the normal distribution.

    Parameters
    ----------
    x_values : ndarray
        The x_values used for the calculation. Can have any shape.
    sigma : float
        The standard deviation of the normal distribution.
    x_offset : float
        The expected value of the normal distribution.
    amp : float, optional
        The amplitude, i.e. the total integral of the normal distribution.
        The default is 1.

    Returns
    -------
    ndarray
        The cumulative distribution function of a normal distribution. Has the
        same shape like x_values.

    """
    x_values = np.asarray(x_values)

    return amp*1/2*(1+erf((x_values-x_offset)/np.sqrt(2*sigma**2)))+y_offset

def cum_dist_normal_with_rise(x_values, sigma, x_offset, slope, amp=1,
                              linear_rise='full'):
    """
    Superposition of cum_dist_normal and a linear function through the origin.

    Parameters
    ----------
    x_values : ndarray
        The x_values used for the calculation.
    sigma : float
        See docstring of cum_dist_normal.
    x_offset : float
        See docstring of cum_dist_normal.
    slope : float
        The slope of the linear function.
    amp : float, optional
        See docstring of cum_dist_normal. The default is 1.
    linear_rise : string, optional
        Allowed values are 'full' (linear rise over the entire x_values range),
        'left' (linear rise only left of x_offset) and 'right' (linear rise
        only right of x_offset). The default is 'full'.

    Returns
    -------
    function_values : ndarray
        The calculated function values.

    """
    x_values = np.asarray(x_values)

    function_values = cum_dist_normal(x_values, sigma, x_offset, amp=amp)
    if linear_rise == 'full':
        function_values += slope * x_values
    else:
        linear_part = np.zeros_like(function_values)
        if linear_rise == 'left':
            linear_mask = x_values<=x_offset
        elif linear_rise == 'right':
            linear_mask = x_values>=x_offset
        linear_part[linear_mask] = (x_values[linear_mask]-x_offset)*slope
        function_values += linear_part
    return function_values

def percolation_growth(x_values, k_e, t_c, amp=1):
    """
    Function for the gel yields of growing networks that follow percolation
    theory.

    Parameters
    ----------
    x_values : ndarray
        The x_values used for the calculation.
    k_e : float
        The efective growth coefficient for the percolating cluster.
    t_c : float
        The critical time when a percolating cluster is formed.
    amp : float, optional
        The plateau value of the gel yield. The default is 1, meaning
        quantitative conversion.

    Returns
    -------
    The calculated function values.

    """
    x_values = np.asarray(x_values)

    return amp*(1-np.exp(-k_e*(x_values - t_c)))

def exp_decay(x_values, amp, half_life, y_offset=0):
    """
    A simple exponential decay function

    Parameters
    ----------
    x_values : ndarray
        The x_values used for calculation.
    amp : float
        The amplitude of the exponential function, i.e. its value at x=0.
    half_life : float
        The x interval at which the function values are halved.
    y_offset : float, optional
        The y offset of the function, i.e. the value it approaches at infinite
        x values. The default is 0.

    Returns
    -------
    The calculated function values.

    """
    x_values = np.asarray(x_values)
    
    return amp*np.exp(-x_values*np.log(2)/half_life)+y_offset

def exp_rise(x_values, amp, time_constant):
    x_values = np.asarray(x_values)
    return amp * (1 - np.exp(-x_values*time_constant))

def exp_rise_2(x_values, amp, exponent, time_constant):
    """
    A function with time dependent rate constant.

    Parameters
    ----------
    x_values : TYPE
        DESCRIPTION.
    amp : TYPE
        DESCRIPTION.
    exponent : TYPE
        DESCRIPTION.
    time_constant : TYPE
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    x_values = np.asarray(x_values)
    return amp * (1 - np.exp(-time_constant* x_values**(exponent+1) / (exponent+1)))

def biexp_rise(x_values, amp_1, time_constant_1, amp_2, time_constant_2):
    x_values = np.asarray(x_values)
    return (amp_1+amp_2) - amp_1*np.exp(-x_values*time_constant_1) - amp_2*np.exp(-x_values*time_constant_2)

def pseudo_second_order(x_values, amp, rate_constant):
    x_values = np.asarray(x_values)
    return (rate_constant * amp**2 * x_values)/(1+rate_constant * amp * x_values)

def cauchy(x_values, n0, n1, n2=0):
    """
    Calculate refractive index using Cauchy's equation.

    Parameters
    ----------
    x_values : ndarray
        The wavelengths in nanometers.
    n0 : float
        First parameter in Cauchy equation.
    n1 : float
        Second parameter in Cauchy's equation.
    n2 : float, optional
        Third parameter in Cauchy's equation. The default is 0.

    Returns
    -------
    The calculated refractive indices for the provided wavelengths.

    """
    x_values = np.asarray(x_values)

    return n0 + n1/x_values**2 + n2/x_values**4

def water_fraction(x_values, n_polymer, n_water=1.333):
    """
    Calculate the water volume fraction in a swollen polymer based on
    refractive index of pure polymer and the swollen polymer.

    Parameters
    ----------
    x_values : ndarray
        The sample refractive indices, i.e. the refractive indices of the
        swollen polymer samples.
    n_polymer : ndarray or float
        The refractive index of the pure polymer. Can be an ndarray of the same
        length like x_values with one value for each sample, or a float that is
        used for all samples.
    n_water : float, optional
        The refractive index of water. The default is 1.333.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    x_values = np.asarray(x_values)
    n_polymer = np.asarray(n_polymer)
    if (len(n_polymer) != len(x_values)) and (len(n_polymer) > 1):
        raise ValueError('n_polymer must contain an equal number of elements'
                         ' like x_values ({}), or must be a single value. '
                         'Instead, it contains {} values.'.format(
                             len(x_values), len(n_polymer)))
    
    return (
        ((x_values**2-1)/(x_values**2+2) - (n_polymer**2-1)/(n_polymer**2+2)) / 
        ((n_water**2-1)/(n_water**2+2)-(n_polymer**2-1)/(n_polymer**2+2))
        )

def power_law(x_values, front_factor, exponent):
    x_values = np.asarray(x_values)

    return front_factor * ((x_values)**exponent)