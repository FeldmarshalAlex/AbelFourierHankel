import numpy as np
import scipy as scp
import matplotlib.pyplot as plt


'''A class for working with the inverse problem. An instance of a class is a specific task statement. 
Properties of the class instance - distributions and graphs'''

class Inverse_problem():


    def __init__(self, d_phi_y: np.array, d_phi_r: np.array, n_r: int, dist_y: float,
                 lambd: float, n_en: float, debug=False):
        """
        Function for initializing class variables.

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

        self.d_phi_y = d_phi_y
        self.d_phi_r = d_phi_r
        self.n_r = n_r
        self.dist_y = dist_y
        self.lambd, self.n_en = lambd, n_en
        self.debug = debug

        self.k = n_en * 2 * np.pi / lambd
        self.y_r = np.linspace(0.0, dist_y, n_r)
        self.d_y = self.y_r[1]-self.y_r[0]

        self.control, self.mode_spline, self.factor = '1,2', '2', 3


    def calculate_rmsd(self, v_1: np.array, v_2: np.array):
        """
        Function for calculating RMSD[v_1, v_2] statistical functional

        :param v_1: first distribution (numpy array)
        :param v_2: second distribution (numpy array)

        :return rmsd: percentage of difference between v_2 and v_1 (float)
        """

        diff = v_1 - v_2
        squared_diff = np.square(diff)
        mean_squared_diff = np.mean(squared_diff)
        rmsd = 100 * np.sqrt(mean_squared_diff) / (np.max(v_1) - np.min(v_1))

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

        v_control = v
        delta_v = delta*max(abs(v))/100

        for i in range(2, len(v)):
            if abs(v_control[i-2]) <= delta_v and abs(v_control[i-1]) <= delta_v and abs(v_control[i]) >= delta_v:
                v_control[i] = 0.0

        return v_control


    def int_dfdydy(self, y: np.array, f: np.array):
        """
        A function for estimating the smoothness of the distribution f obtained in the self.spline procedure

        :param y: values of the distribution argument f (numpy array)
        :param f: values of the distribution f (numpy array)

        :return int_df_dydy: the value of the integral of the square of the second derivative of the distribution f (float)
        :return df_dydy: the values of the second derivative of the distribution f (numpy array)
        """

        df_dy = np.diff(f)/np.diff(y)
        df_dydy = np.diff(df_dy)/np.diff(y[1:])
        int_df_dydy = sum(df_dydy**2)

        return int_df_dydy, df_dydy


    def spline_line(self, v: np.array, span: int):
        """
        Function for correcting the result of the self.spline function: suppresses the rounding of the ends of the v distribution

        :param v: the v distribution obtained after applying the self.spline function (numpy array)
        :param span: the number of points in the distribution v for which the roundabout measure is checked (int)

        :return spline: v distribution with straightened tails (numpy array)
        """

        spline = np.convolve(v, np.ones(span * 2 + 1) / (span * 2 + 1), mode="same")
        spline[0] = np.average(v[:span])

        for i in range(1, span + 1):
            if abs( spline[i] - np.average(v[:i + span]) ) < 20.0 * abs(spline[i]):
                spline[i]  = np.average(v[:i + span])
            if abs( spline[-i] - np.average(v[-i - span:]) ) < 20.0 * abs(spline[-i]):
                spline[-i] = np.average(v[-i - span:])

        return  spline


    def spline(self, y: np.array, f: np.array, mode_center=False):
        """
        A function for smoothing the distribution of f, presented in a radial form

        :param y: values of the f distribution argument in scale on the O'r` axis (numpy array)
        :param f: values of the f distribution (numpy array)
        :param mode_center: configuration of the code for determining whether to smooth the f distribution in radial (O'r`)
                            or expanded (O'y`) (bool)

        :return spline: smoothed the f distribution (numpy array)
        """

        n = len(f)

        if mode_center is True:
            f_dist = np.concatenate( ( f[::-1], f[1:]) )
            y_dist = np.concatenate( (-y[::-1], y[1:]) )

        elif mode_center is False:
            f_dist, y_dist = f, y

        span = int( f_dist.shape[0] * 0.01 )
        if span == 0: span = 1

        spline_1 = self.spline_line(v=f_dist, span=span)
        int_df_dydy_1, _ = self.int_dfdydy(f=spline_1, y=y_dist)

        spline_2 = self.spline_line(v=spline_1, span=span)
        int_df_dydy_2, _ = self.int_dfdydy(f=spline_2, y=y_dist)

        d_int_df_dydy = 100 * abs( int_df_dydy_1 - int_df_dydy_2 ) / int_df_dydy_1

        spline = spline_1

        while d_int_df_dydy > 10*(1+100/n):

            spline_1 = self.spline_line(v=spline, span=span)
            int_df_dydy_1, _ = self.int_dfdydy(f=spline_1, y=y_dist)

            spline_2 = self.spline_line(v=spline_1, span=span)
            int_df_dydy_2, _ = self.int_dfdydy(f=spline_2, y=y_dist)

            d_int_df_dydy = 100 * ( int_df_dydy_1 - int_df_dydy_2 ) / int_df_dydy_1

            spline = spline_1

        if mode_center is True:
            return spline[n-1:]

        elif mode_center is False:
            return spline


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

        rule, count, error_con, new_n_r, new_d_phi_r, epsilon = True, 0, 100.0, self.n_r, d_phi_r, epsilon_r
        while error_con > 1.0 and rule is True:

            count += 1

            d_nr = (self.factor-1)*new_n_r

            new_d_phi_r = list(new_d_phi_r) + list( np.zeros(d_nr) )

            sum_factor_past = sum( [ self.factor**i for i in range(count-1) ] )
            edge_past = int( self.n_r * (self.factor-1) * sum_factor_past )

            sum_factor_now = sum( [ self.factor**i for i in range(count) ] )
            edge_now = int( self.n_r * (self.factor-1) * sum_factor_now )

            new_dist_y = self.d_y*(new_n_r+d_nr)
            new_y_r = np.linspace(0, new_dist_y, new_n_r+d_nr)

            new_epsilon = self.Hankel_transformation(y_r=new_y_r, d_phi_r=new_d_phi_r, edge=edge_now)

            rmsd_cycle = self.calculate_rmsd(v_1=epsilon, v_2=new_epsilon)

            if rmsd_cycle - error_con > 10.0: rule = False

            else:

                error_con = self.calculate_rmsd(v_1=epsilon, v_2=new_epsilon)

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

                new_n_r, epsilon = new_n_r+d_nr, new_epsilon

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

        n_r = len(y_r)
        d_y = y_r[1] - y_r[0]
        
        # Direct Fourier transform
        d_phi_padded = np.concatenate([d_phi_r, d_phi_r[-2:0:-1]])
        F_dphi = scp.fft.rfft(d_phi_padded)
        f = scp.fft.rfftfreq(len(d_phi_padded), d_y)
        F_dphi *= d_y
    
        if '1' in self.control:
            F_dphi_emission = self.emission_control(v=F_dphi, delta=0.5)
        else:
            F_dphi_emission = F_dphi
    
        if '1' in self.mode_spline:
            F_dphi_spline = self.spline(y=f, f=F_dphi_emission, mode_center=False)
        else:
            F_dphi_spline = F_dphi_emission
    
        F_dphi = F_dphi_spline
    
        # Optimized numerical integration
        epsilon = np.zeros(n_r - edge)
        
        # Precomputing frequently used values
        f_pos = f[f > 0]
        F_dphi_pos = F_dphi[f > 0]
        
        if len(f_pos) == 0:
            return epsilon
        
        # Using vector operations instead of a loop
        for iy in range(n_r - edge):
            radius = max(y_r[iy], 1e-15)
            
            # Vector calculation of the integral
            integrand = F_dphi_pos * scp.special.jv(0, 2 * np.pi * radius * f_pos) * f_pos
            epsilon[iy] = np.trapz(integrand, f_pos)
        
        # Physical scaling
        epsilon *= 4 * np.pi / self.k
        
        # Quality control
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
    
        return epsilon_spline


    def interpolation_of_distribution(self):
        """
        A function for smoothing the phase shift distribution from the experiment, provided in radial form

        :return d_phi_smooth_r: smoothed phase shift distribution in radial form (numpy array)
        """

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

        return d_phi_smooth_r


    def main(self):
        """
        A function for launching a method for restoring the dielectric constant of a phase object based on the distribution
        phase shift of electromagnetic radiation on the output plane of this object

        :return [epsilon_r, rmsd]: an array of two elements, where epsilon_r is the reconstructed dielectric distribution
                                   permeability of the phase object, rmsd is the upper value of the method error in percent
                                   ([numpy array, float])
        """

        d_phi_smooth_r = self.interpolation_of_distribution()
        d_phi_smooth_y = np.concatenate( (d_phi_smooth_r[::-1], d_phi_smooth_r[1:]) )

        rmsd = self.calculate_rmsd(v_1=self.d_phi_y, v_2=d_phi_smooth_y) + 2.0

        epsilon_r = self.Hankel_transformation(y_r=self.y_r, d_phi_r=d_phi_smooth_r)

        epsilon_r = self.adding_zeros(d_phi_r=d_phi_smooth_r, epsilon_r=epsilon_r)

        return [epsilon_r, rmsd]
