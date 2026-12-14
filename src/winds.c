#include <math.h>
#include <stdint.h>
static double loss(double t){
    if(t<=0.00275) return 0;
    double x=log10(t)+9.;
    return fmax(0.,-0.01*(x*x)+0.288*x-1.42);
}
// Same row and radial order as age_deposited_stars for inactive carriers.
void age(int n,int bins,double t,int64_t *idx,double *last,double *birth,double *mass,double *seed,double *dep,double *sum,double *field){
    for(int k=0;k<n;k++){
        int i=idx[k];
        if(last[i]>=t) continue;
        double d=loss(t-birth[i])-loss(last[i]-birth[i]);
        last[i]=t;
        if(!d) continue;
        double denom=sum[3*i+2];
        for(int j=0;j<bins;j++){
            double *v=dep+3*(i*bins+j)+2;
            if(!*v) continue;
            double next=fmax(0.,*v-(mass[i]-seed[i])*(*v)/denom*d);
            double removed=*v-next;
            *v=next;
            sum[3*i+2]-=removed;
            field[3*j+2]-=removed;
        }
    }
}
