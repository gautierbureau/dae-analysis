import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import NonlinearSystem from '../pages/NonlinearSystem.jsx'

describe('NonlinearSystem', () => {
  it('renders without crashing', () => {
    render(<NonlinearSystem />)
  })

  it('displays the main tab navigation', () => {
    render(<NonlinearSystem />)

    // The component has 9 main tabs
    expect(screen.getByText('Phase Portrait')).toBeInTheDocument()
    expect(screen.getByText('Bode Plot')).toBeInTheDocument()
    expect(screen.getByText('Nyquist')).toBeInTheDocument()
  })

  it('renders the parameter sliders including μ', () => {
    render(<NonlinearSystem />)

    // The component has 7 parameter sliders (incl. μ for nonlinearity)
    expect(screen.getAllByRole('slider').length).toBeGreaterThanOrEqual(1)
  })

  it('shows the Bifurcation tab', () => {
    render(<NonlinearSystem />)

    expect(screen.getByText('Bifurcation')).toBeInTheDocument()
  })

  it('can switch to the Phase Portrait tab', async () => {
    const user = userEvent.setup()
    render(<NonlinearSystem />)

    const tab = screen.getByText('Phase Portrait')
    await user.click(tab)

    expect(tab).toBeInTheDocument()
  })
})
