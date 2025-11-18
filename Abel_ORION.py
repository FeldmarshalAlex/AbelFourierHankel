import time
import threading
import numpy as np
import scipy as scp
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


'''A class for creating a cache of zero-order Bessel function values (J0). An instance of the class is a cache 
of precomputed J0 values'''

class BesselCache:

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """
        Implementation of the Singleton pattern with thread-safe cache initialization for the BesselCache class

        :param cls: a class for which a single instance is created
        :return cls._instance: the only instance of the BesselCache class
        """

        with cls._lock:
            if cls._instance is None:
                cls._instance = super(BesselCache, cls).__new__(cls)
                cls._instance._init_cache()
            return cls._instance


    def _init_cache(self):
        """
        Initializing the cache

        :return self.cache: empty cache for an instance of the BesselCache class
        :return self.max_cache_size: the maximum number of ranges in which the interpolated values are defined
                                     precomputed values of J0
        :return self._precompute_range: calling a function that creates a cache with interpolated precomputed values
                                        J0 for each range
        """

        self.cache = {}
        self.max_cache_size = 10

        self._precompute_range(0, 1000, 100000)


    def _precompute_range(self, x_min, x_max, num_points):
        """
        Precomputation and subsequent interpolation of J0 values for a range

        :param x_min: start of the range
        :param x_max: end of range
        :param num_points: the number of points in the range

        :return self.cache: cache with interpolated precomputed values of J0 in the range
        """

        print(f"🔧  Precomputing J0 by [{x_min}, {x_max}] with {num_points} points...")

        key = (x_min, x_max, num_points)
        if key in self.cache:
            return self.cache[key]

        x_values = np.linspace(x_min, x_max, num_points)
        j0_values = scp.special.jv(0, x_values)
        
        # Interpolation
        interpolator = interp1d(x_values, j0_values,
                                kind='cubic',
                                bounds_error=False,
                                fill_value="extrapolate")
        
        self.cache[key] = {
            'x_min': x_min,
            'x_max': x_max, 
            'x_values': x_values,
            'j0_values': j0_values,
            'interpolator': interpolator
        }
        
        # Cache size limit
        if len(self.cache) > self.max_cache_size:
            oldest_key = next(iter(self.cache.keys()))
            del self.cache[oldest_key]
            
        return self.cache[key]


    def get_j0(self, x):
        """
        Calling the cache with interpolated precomputed values of J0

        :param x: the range for which the cache is called

        :return best_range['interpolator'](x): interpolated precomputed values of J0 for a given x
        """

        if isinstance(x, (int, float)):
            x = np.array([x])
        
        # Checking whether the range is available in the cache
        best_range = None
        for key, data in self.cache.items():
            if np.all(x >= data['x_min']) and np.all(x <= data['x_max']):
                best_range = data
                break

        # Calling self._precompute_range to get the interpolated precomputed values of J0 that did not exist in the cache
        # for the specified x
        if best_range is None:
            x_min, x_max = float(np.min(x)), float(np.max(x))
            margin = 0.1 * (x_max - x_min) # Increase the range by 10%
            x_min = max(0, x_min - margin)
            x_max = x_max + margin
            
            num_points = min(100000, max(1000, int(1000 * (x_max - x_min))))
            best_range = self._precompute_range(x_min, x_max, num_points)

        return best_range['interpolator'](x)


# Global cache
bessel_cache = BesselCache()


'''A class for working with the inverse problem. An instance of a class is a specific task statement. 
Properties of the class instance - distributions and graphs'''

class Inverse_problem():

    def __init__(self, d_phi_y: np.array, d_phi_r: np.array, n_r: int, dist_y: float,
                 lambd: float, n_en: float, debug=False):
        """
        Function for initializing class variables

        :param d_phi_y: phase shift distribution on the output plane of an object along the O'y` axis with an equal number
                        of points on both sides of the symmetry point (n_y=2*n_r-1) (numpy array)
        :param d_phi_r: previous distribution in the radial representation (numpy array)
        :param n_r: number of points on the scale along the O'r` axis (int)
        :param dist_y: half the length of the scale along the O'y` (float)
        :param lambd: wavelength of electromagnetic radiation (float)
        :param n_en: refractive index of the medium (float)
        :param debug: configuration of the code for checking its operation (bool)

        :return self.d_phi_y: phase shift distribution on the output plane of the object along the O'y` axis with an equal
                              amount points on either side of the symmetry point (n_y=2*n_r-1) (numpy array)
        :return self.d_phi_r: previous distribution in the radial representation (numpy array)
        :return self.n_r: number of points on the scale along the O'r` axis (int)
        :return self.dist_y: half of the scale length by O'y` (float)
        :return self.lambd: wavelength of electromagnetic radiation (float)
        :return self.n_en: refractive index (float)
        :return self.debug: configuration of the code to check its operation (bool)
        :return self.k: wave number (float)
        :return self.y_r: coordinates of points along the O'r` axis (numpy array)
        :return self.d_y: scale step between points (float)
        :return self.control: configuration of the code to start/ignore the self.emission_control function:
                              1 - start, 2 - ignore (string)
        :return self.mode_spline: configuration of the code for starting/ignoring the self.spline function:
                                  1 - start, 2 - ignore (string)
        :return self.factor: the configuration of the code to determine how many times the number of points in one will
                             increase in the loop of the function self.adding_zeros (int)
        """

        start_time = time.time()
        
        self.d_phi_r = d_phi_r
        self.d_phi_y = d_phi_y
        self.n_r = n_r
        self.dist_y = dist_y
        self.lambd, self.n_en = lambd, n_en
        self.debug = debug

        self.k = n_en * 2 * np.pi / lambd
        self.y_r = np.linspace(0.0, dist_y, n_r)
        self.d_y = dist_y / (n_r - 1)

        self.control, self.mode_spline, self.factor = '1,2', '2', 3
        
        end_time = time.time()

        print(f"⏱️  __init__ completed for: {(end_time - start_time)*1000:.2f} ms")


    def calculate_rmsd(self, v_1: np.array, v_2: np.array):
        """
        Function for calculating RMSD[v_1, v_2] statistical functional

        :param v_1: first distribution (numpy array)
        :param v_2: second distribution (numpy array)

        :return rmsd: percentage of difference between v_2 and v_1 (float)
        """

        start_time = time.time()
        
        diff = v_1 - v_2
        squared_diff = np.square(diff)
        mean_squared_diff = np.mean(squared_diff)
        rmsd = 100*np.sqrt(mean_squared_diff) / (np.max(v_1) - np.min(v_1))

        end_time = time.time()

        print(f"⏱️  calculate_rmsd completed for: {(end_time - start_time)*1000:.2f} ms")
        
        return rmsd


    def emission_control(self, v: np.array, delta: float):
        """
        Function for suppressing outliers in the distribution v: if the two previous points modulo the value did not
        exceed the threshold, if the value in question has exceeded, then its value is equal to zero. Threshold - percentage
        (delta) of the maximum value the modulus of a point in the v distribution

        :param v: distribution with outliers of values (numpy array)
        :param delta: percentage of the maximum modulus of the points in the distribution to determine the outlier
                      threshold (float)

        :return v_control: distribution with suppressed outliers of values (numpy array)
        """

        start_time = time.time()
        
        v_control = v
        delta_v = delta*max(abs(v))/100

        for i in range(2, len(v)):
            if abs(v_control[i-2]) <= delta_v and abs(v_control[i-1]) <= delta_v and abs(v_control[i]) >= delta_v:
                v_control[i] = 0.0

        end_time = time.time()

        print(f"⏱️  emission_control completed for: {(end_time - start_time)*1000:.2f} ms")
        
        return v_control


    def int_dfdydy(self, y: np.array, f: np.array):
        """
        A function for estimating the smoothness of the distribution f obtained in the self.spline procedure

        :param y: values of the distribution argument f (numpy array)
        :param f: values of the distribution f (numpy array)

        :return int_df_dydy: the value of the integral of the square of the second derivative of the distribution f (float)
        :return df_dydy: the values of the second derivative of the distribution f (numpy array)
        """

        start_time = time.time()
        
        df_dy = np.diff(f)/np.diff(y)
        df_dydy = np.diff(df_dy)/np.diff(y[1:])
        int_df_dydy = sum(df_dydy**2)

        end_time = time.time()

        print(f"⏱️  int_dfdydy completed for: {(end_time - start_time)*1000:.2f} ms")
        
        return int_df_dydy, df_dydy


    def spline_line(self, v: np.array, span: int):
        """
        Function for correcting the result of the self.spline function: suppresses the rounding of the ends of the v distribution

        :param v: the v distribution obtained after applying the self.spline function (numpy array)
        :param span: the number of points in the distribution v for which the roundabout measure is checked (int)

        :return spline: v distribution with straightened tails (numpy array)
        """

        start_time = time.time()
        
        spline = np.convolve(v, np.ones(span * 2 + 1) / (span * 2 + 1), mode="same")
        spline[0] = np.average(v[:span])

        for i in range(1, span + 1):
            if abs( spline[i] - np.average(v[:i + span]) ) < 20.0 * abs(spline[i]):
                spline[i]  = np.average(v[:i + span])
            if abs( spline[-i] - np.average(v[-i - span:]) ) < 20.0 * abs(spline[-i]):
                spline[-i] = np.average(v[-i - span:])

        end_time = time.time()

        print(f"⏱️  spline_line completed for: {(end_time - start_time)*1000:.2f} ms")
        
        return spline


    def spline(self, y: np.array, f: np.array, mode_center=False):
        """
        A function for smoothing the distribution of f, presented in a radial form

        :param y: values of the f distribution argument in scale on the O'r` axis (numpy array)
        :param f: values of the f distribution (numpy array)
        :param mode_center: configuration of the code for determining whether to smooth the f distribution in radial (O'r`)
                            or expanded (O'y`) (bool)

        :return result: smoothed the f distribution (numpy array)
        """

        start_time = time.time()
        
        n = len(f)

        # Unfolding the radial distribution
        if mode_center is True:
            f_dist = np.concatenate( ( f[::-1], f[1:]) )
            y_dist = np.concatenate( (-y[::-1], y[1:]) )

        # Keeping the radial distribution the same
        elif mode_center is False:
            f_dist, y_dist = f, y

        # Determining the number of neighboring points for which the tails will be averaged
        span = int( f_dist.shape[0] * 0.01 )
        if span == 0: span = 1

        # The first iteration of smoothing and determining how much will change integral of the square of the second derivative
        # with the following smoothing
        spline_1 = self.spline_line(v=f_dist, span=span)
        int_df_dydy_1, _ = self.int_dfdydy(f=spline_1, y=y_dist)

        spline_2 = self.spline_line(v=spline_1, span=span)
        int_df_dydy_2, _ = self.int_dfdydy(f=spline_2, y=y_dist)

        d_int_df_dydy = 100 * abs( int_df_dydy_1 - int_df_dydy_2 ) / int_df_dydy_1

        spline = spline_1

        # Running the next iteration of smoothing if the change in the integral of the square of the second derivative
        # is still large
        iteration_count = 0
        while d_int_df_dydy > 10*(1+100/n) and iteration_count < 100: # Infinite loop protection
            iteration_count += 1
            
            spline_1 = self.spline_line(v=spline, span=span)
            int_df_dydy_1, _ = self.int_dfdydy(f=spline_1, y=y_dist)

            spline_2 = self.spline_line(v=spline_1, span=span)
            int_df_dydy_2, _ = self.int_dfdydy(f=spline_2, y=y_dist)

            d_int_df_dydy = 100 * ( int_df_dydy_1 - int_df_dydy_2 ) / int_df_dydy_1

            spline = spline_1

        # Converting an expanded smoothed distribution to a radial view
        if mode_center is True:
            result = spline[n-1:]
        elif mode_center is False:
            result = spline

        end_time = time.time()

        print(f"⏱️  spline completed for: {(end_time - start_time)*1000:.2f} ms ( iterations: {iteration_count} )")
        
        return result


    def adding_zeros(self, d_phi_r: np.array, epsilon_r: np.array):
        """
        A function for interpolating the spectrum of the integral transformation, through which the inverse problem
        is solved: the d_phi_r distribution on the right is supplemented with points with zero values, and the inverse
        problem is solved again by epsilon_r recovery and determines the degree of increase in the accuracy of the epsilon_r
        recovery method through counting RMSD[epsilon_r, new_epsilon_r] statistical functionality

        :param d_phi_r: radial phase shift distribution (numpy array)
        :param epsilon_r: distribution of reduced permittivity in radial form (numpy array)

        :return epsilon: improved distribution of restored permittivity in radial form (numpy array)
        """

        start_time = time.time()
        
        rule, count, error_con, new_n_r, new_d_phi_r, epsilon = True, 0, 100.0, self.n_r, d_phi_r, epsilon_r
        factor_minus_one = self.factor - 1
        hankel_time_total = 0
        rmsd_time_total = 0
        
        while error_con > 1.0 and rule is True and count < 20:  # Infinite loop protection
            count += 1

            d_nr = factor_minus_one * new_n_r
            new_d_phi_r = np.concatenate([new_d_phi_r, np.zeros(d_nr)])

            sum_factor_past = (self.factor**(count-1) - 1) / factor_minus_one if factor_minus_one != 0 else count-1
            edge_past = int(self.n_r * factor_minus_one * sum_factor_past)

            sum_factor_now = (self.factor**count - 1) / factor_minus_one if factor_minus_one != 0 else count
            edge_now = int(self.n_r * factor_minus_one * sum_factor_now)
    
            new_dist_y = self.d_y * (new_n_r + d_nr)
            new_y_r = np.linspace(0, new_dist_y, new_n_r + d_nr)

            hankel_start = time.time()
            new_epsilon = self.Hankel_transformation(y_r=new_y_r, d_phi_r=new_d_phi_r, edge=edge_now)
            hankel_time_total += time.time() - hankel_start

            rmsd_start = time.time()
            rmsd_cycle = self.calculate_rmsd(v_1=epsilon, v_2=new_epsilon)
            rmsd_time_total += time.time() - rmsd_start
    
            if rmsd_cycle - error_con > 10.0: 
                rule = False
            else:
                error_con = rmsd_cycle
    
                if self.debug is True:
                    plt.plot(self.y_r, epsilon, label=f'cd={count - 1}')
                    plt.plot(self.y_r, new_epsilon, label=f'cd={count}')
                    plt.title(r'$RMSD[\epsilon^{*}_{cd=n}(r),\epsilon^{*}_{cd=n+1}(r)]$ = ' + str(round(error_con, 2))+'%')
                    plt.xlabel('$r,$ $\mu m$')
                    plt.ylabel('$\epsilon(r),$')
                    plt.legend(loc='lower right')
                    plt.grid()
                    plt.show()
                    plt.close()
    
                new_n_r, epsilon = new_n_r + d_nr, new_epsilon

        end_time = time.time()
        total_time = (end_time - start_time) * 1000

        print(f"⏱️  adding_zeros completed for: {total_time:.2f} ms")
        print(f"    ↳ Iterations: {count}, Hankel: {hankel_time_total*1000:.2f} ms, RMSD: {rmsd_time_total*1000:.2f} ms")
        
        return epsilon


    def Hankel_transformation(self, y_r: np.array, d_phi_r: np.array, edge=0):
        """
        A function for optimized numerical integration with precomputation in the dielectric reduction method permeability

        :param y_r: coordinates of points along the O'r` axis (numpy array)
        :param d_phi_r: distribution of the phase shift in the radial representation along the O'r` axis (numpy array)
        :param edge: parameter of the self function.Hankel_transformation, which determines how many points need to be cut
        the distributions start at the end. Required to work with the self.adding_zeros function (int)

        :return epsilon_spline: distribution of reduced permittivity in radial form (numpy array)
        """

        start_time = time.time()
        
        n_r = len(y_r)
        d_y = y_r[1] - y_r[0]
    
        # Direct Fourier transform
        fft_start = time.time()
        d_phi_padded = np.concatenate([d_phi_r, d_phi_r[-2:0:-1]])
        F_dphi = scp.fft.rfft(d_phi_padded)
        f = scp.fft.rfftfreq(len(d_phi_padded), d_y)
        F_dphi *= d_y
        fft_time = time.time() - fft_start
    
        if '1' in self.control:
            F_dphi_emission = self.emission_control(v=F_dphi, delta=0.5)
        else:
            F_dphi_emission = F_dphi
    
        if '1' in self.mode_spline:
            F_dphi_spline = self.spline(y=f, f=F_dphi_emission, mode_center=False)
        else:
            F_dphi_spline = F_dphi_emission
    
        F_dphi = F_dphi_spline
    
        # Hankel transformation with a cache of J0 values
        hankel_start = time.time()
        
        total_points = n_r - edge
        epsilon = np.zeros(total_points)

        # Creating a matrix of all arguments
        radius_matrix = y_r[:total_points, np.newaxis]
        f_matrix = f[np.newaxis, :]
        arguments_matrix = 2 * np.pi * radius_matrix * f_matrix
        
        print(f"🔧  Using the J0 cache for the matrix {arguments_matrix.shape}...")
        
        # The only cache call is for the argument matrix
        kernel_matrix = bessel_cache.get_j0(arguments_matrix)
        
        # Vectorized integral calculation
        integrand_matrix = F_dphi * kernel_matrix * f_matrix
        epsilon = np.trapz(integrand_matrix, x=f, axis=1)
        
        epsilon *= 4 * np.pi / self.k
        hankel_time = time.time() - hankel_start
    
        # Post-processing
        if '2' in self.control:
            epsilon_emission = self.emission_control(v=epsilon, delta=0.5)
        else:
            epsilon_emission = epsilon
    
        if edge == 0:
            if '2' in self.mode_spline:
                epsilon_spline = self.spline(y=y_r, f=epsilon_emission, mode_center=True)
            else:
                epsilon_spline = epsilon_emission
        else:
            if '2' in self.mode_spline:
                epsilon_spline = self.spline(y=y_r[:-edge], f=epsilon_emission, mode_center=True)
            else:
                epsilon_spline = epsilon_emission
    
        end_time = time.time()
        total_time = (end_time - start_time) * 1000

        print(f"⏱️  Hankel_transformation completed for: {total_time:.2f} ms")
        print(f"   ↳ FFT: {fft_time*1000:.2f} ms, Hankel: {hankel_time*1000:.2f} ms")
        
        return epsilon_spline


    def interpolation_of_distribution(self):
        """
        A function for smoothing the phase shift distribution from the experiment, provided in radial form

        :return d_phi_smooth_r: smoothed phase shift distribution in radial form (numpy array)
        """

        start_time = time.time()

        d_phi_smooth_r = self.spline(f=self.d_phi_r, y=self.y_r, mode_center=True)

        if self.debug is True:
            plt.plot(self.y_r, self.d_phi_r, 'o--', linewidth=3, markersize=5, color='black',
                     label=r'$\delta\phi^{experiment}_{symmetrical}(r)$')
            plt.plot(self.y_r, d_phi_smooth_r, linewidth=2, markersize=4, color='blue',
                     label=r'$\delta\phi^{*}(r)$')
            plt.xlabel('$r,$ $\mu m$')
            plt.ylabel('$\delta\phi,$ $rad$')
            plt.legend(loc='lower right')
            plt.grid()
            plt.show()
            plt.close()

        end_time = time.time()

        print(f"⏱️ interpolation_of_distribution completed for: {(end_time - start_time)*1000:.2f} ms")
        
        return d_phi_smooth_r


    def main(self):
        """
        A function for launching a method for restoring the dielectric constant of a phase object based on the distribution
        phase shift of electromagnetic radiation on the output plane of this object

        :return [epsilon_r, rmsd]: an array of two elements, where epsilon_r is the reconstructed dielectric distribution
                                   permeability of the phase object, rmsd is the upper value of the method error in percent
                                   ([numpy array, float])
        """

        print("🚀 Starting main...")

        total_start_time = time.time()
        
        start_time = time.time()
        d_phi_smooth_r = self.interpolation_of_distribution()
        d_phi_smooth_y = np.concatenate( (d_phi_smooth_r[::-1], d_phi_smooth_r[1:]) )
        interpolation_time = time.time() - start_time

        start_time = time.time()
        rmsd = self.calculate_rmsd(v_1=self.d_phi_y, v_2=d_phi_smooth_y)
        rmsd_time = time.time() - start_time

        start_time = time.time()
        epsilon_r = self.Hankel_transformation(y_r=self.y_r, d_phi_r=d_phi_smooth_r)
        hankel_time = time.time() - start_time

        start_time = time.time()
        epsilon_r = self.adding_zeros(d_phi_r=d_phi_smooth_r, epsilon_r=epsilon_r)
        adding_zeros_time = time.time() - start_time

        total_time = time.time() - total_start_time
        
        print("\n📊 GENERAL TIME STATISTICS:")
        print(f"├── interpolation_of_distribution: {interpolation_time*1000:.2f} ms")
        print(f"├── calculate_rmsd: {rmsd_time*1000:.2f} ms")
        print(f"├── Hankel_transformation: {hankel_time*1000:.2f} ms")
        print(f"├── adding_zeros: {adding_zeros_time*1000:.2f} ms")
        print(f"└── TOTAL TIME: {total_time*1000:.2f} ms")

        return [epsilon_r, rmsd]